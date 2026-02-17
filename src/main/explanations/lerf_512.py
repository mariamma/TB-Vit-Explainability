import torch
import numpy as np
import argparse
from collections import OrderedDict
from torch.utils.data import DataLoader
from ..vit_model.ViTmodel import VisionTransformer
from ..tb_vit.tb_dataloader import TBDataset
from ..tb_vit.tb_mimic_dataloader import TBMimicDataset
from tqdm import tqdm
import os
from torchvision import transforms
from PIL import Image
import pandas as pd
import torch.nn.functional as F


TB_columns = ['Normal', 'Tuberculosis']
TB_MIMIColumns = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema','Enlarged Cardiomediastinum',
    'Fracture','Lung Lesion','Lung Opacity','No Finding','Pleural Effusion',
    'Pleural Other','Pneumonia','Pneumothorax','Support Devices','Tuberculosis'
]

def compute_lerf(sample_image, image_name, explanation, model, IMG_SIZE=518, replacement_type="max"):
    """
    image: (1,C,H,W)
    saliency: (H,W)
    model: classification model
    target_class: int
    """
    # print("Image name:", image_name)

    target_index = -1
    explanation = explanation.cpu()
    img = Image.open(image_name[0]).convert('RGB')
    to_tensor = transforms.ToTensor()
    resize_to_tensor = transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.Lambda(lambda img: transforms.functional.crop(img, 0, 0, 512, 512)),
            transforms.ToTensor()
            ])
    to_normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])

    # print("sample_image: ", sample_image.shape)
    with torch.no_grad():
        output = model(sample_image)    
    # print("Original output: ", output)
    
    limit_number_generated_samples = 10
    compute_LeRF = True
    q = 100. / limit_number_generated_samples
    qs = [q * (i - 1) for i in range(limit_number_generated_samples, 0, -1)]
    # print("qs: ", qs)
    percentiles = np.percentile(explanation, qs)

    result = {}
    if compute_LeRF:
        for i in range(len(percentiles)-1, -1, -1):
            fudged_image = resize_to_tensor(img.copy())
            if replacement_type == "max":
                color = (fudged_image.max(), fudged_image.max(), fudged_image.max())
            elif replacement_type == "min":
                color = (fudged_image.min(), fudged_image.min(), fudged_image.min())
            
            # print("max:", fudged_image.max(), " min:", fudged_image.min())
            indices = np.where(explanation <= percentiles[i])
            # print("indices: ", indices[0], indices[1])
            # print(fudged_image[:, indices[0], indices[1]])
            fudged_image[:, indices[0], indices[1]] = torch.tensor(color).view(3,1)
            # print(fudged_image[:, indices[0], indices[1]])

            model_input = to_normalize(fudged_image.unsqueeze(0))
            model_input = model_input.to(device)
            with torch.no_grad():
                pert_output = model(model_input)
            # print("Pert output:", pert_output)
            # print(output[0][target_index], pert_output[0][target_index])
            result[f"output_{len(percentiles)-i}"] = output[0][target_index].cpu().numpy() - pert_output[0][target_index].cpu().numpy()
            # print(len(percentiles)-i, result[f"output_{len(percentiles)-i}"])
            # print(i, result[f"output_{i}"])
        
    return result


def clean_load(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    new_state_dict = {k.replace("model.", ""): v for k, v in checkpoint.items()}
    model.load_state_dict(new_state_dict)
    # state_dict = checkpoint['state_dict']
    # # Remove 'module.' prefix from DataParallel
    # new_state_dict = OrderedDict()
    # for k, v in state_dict.items():
    #     name = k[7:] if k.startswith('module.') else k
    #     new_state_dict[name] = v
    # model.load_state_dict(new_state_dict, strict=True)
    return model    

    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--patch_size', type=int, default=16, help='Learning rate')
    parser.add_argument('--dataset', type=str, default="TB", choices=["TB", "MIMIC_TB", "NIH_TB"], help='Choose dataset: TB, MIMIC_TB, or NIH_TB')
    parser.add_argument('--saliency_dir', type=str, default='', help='Learning rate')
    parser.add_argument('--pred_file', type=str, default='', help='Learning rate')
    parser.add_argument('--replacement_type', type=str, default='max', help='replacement type')
    parser.add_argument('--checkpoint', type=str, default='', help='checkpoint')
    parser.add_argument('--image_size', type=int, default=14, help='Learning rate')
    
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device} on saliency_dir: {args.saliency_dir}")
    
    IMG_SIZE = args.image_size
    PATCH_SIZE = args.patch_size
    SAL_IMG_SIZE = 512
    # IMG_SIZE = 518
    # PATCH_SIZE = 14
    
    checkpoint_path = args.checkpoint # "/data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit/lr:0.003_kind-aardvark-8vits16_epoch19.pth"

    if args.dataset=="TB":
        columns = TB_columns
        val_dataset = TBDataset(columns=TB_columns, split="val", img_size=(IMG_SIZE, IMG_SIZE), send_imagename=True)
    elif args.dataset=="MIMIC_TB":
        columns = TB_MIMIColumns
        val_dataset = TBMimicDataset(columns=TB_MIMIColumns, split="val", img_size=(IMG_SIZE, IMG_SIZE), send_imagename=True, supress_mimic=True)    
    
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False)
    
    # Initialize ViT model
    model = VisionTransformer(img_size=IMG_SIZE, n_classes=len(columns),
        patch_size=PATCH_SIZE, embed_dim=768, depth=12, n_heads=12, mlp_ratio=4, qkv_bias=True,
        ).to(device)
    
    model = clean_load(model, checkpoint_path)
    model.eval()
    # Explainability with Grad-Attention Rollout
    print("\nGenerating explanations...")

    row_list = []
    for image_name_full, images, labels in tqdm(val_loader):
        # Get a sample image
        sample_image = images.to(device)
        
        image_name = image_name_full[0].split("/")[-1]
        
        saliency = torch.load(os.path.join(args.saliency_dir, image_name.rsplit('.', 1)[0]+".pt"))
        if saliency.shape[0] != SAL_IMG_SIZE:
            saliency = saliency.unsqueeze(0).unsqueeze(0)
            # Resize to (1,1,518,518)
            saliency_resized = F.interpolate(saliency, size=(SAL_IMG_SIZE, SAL_IMG_SIZE), mode='bilinear', align_corners=False)
            # Remove batch & channel dims if needed: (518,518)
            saliency = saliency_resized.squeeze(0).squeeze(0)

        row = compute_lerf(sample_image, image_name_full, saliency, model, IMG_SIZE=IMG_SIZE, replacement_type=args.replacement_type)
        row['image_name'] = image_name
        row_list.append(row)
    df = pd.DataFrame(row_list)    
    for i in range(0, 10):
        print(i, np.linalg.norm(df[f"output_{i+1}"]))
