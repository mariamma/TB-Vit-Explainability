import torch
from torch.utils.data import DataLoader
from ..vit_model.ViTmodel import VisionTransformer
from ..tb_vit.tb_dataloader import TBDataset
from ..tb_vit.tb_mimic_dataloader import TBMimicDataset
from collections import OrderedDict
import argparse
from tqdm import tqdm
import pandas as pd
import os


TB_columns = ['Normal', 'Tuberculosis']
TB_MIMIColumns = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema','Enlarged Cardiomediastinum',
    'Fracture','Lung Lesion','Lung Opacity','No Finding','Pleural Effusion',
    'Pleural Other','Pneumonia','Pneumothorax','Support Devices','Tuberculosis'
]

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


def save_outputs_preds(logits, labels, num_classes):
    probs = torch.sigmoid(logits)
    all_outputs = probs.cpu().detach().numpy()
    # print("all_outputs:", all_outputs)
    all_preds = (all_outputs > 0.5).astype(int)
    data = {}
    # print("num_classes:", num_classes)
    # create columns output_0 ... output_N
    for i in range(num_classes):
        data[f"output_{i}"] = all_preds[0][i].item() 

    # create columns pred_0 ... pred_N
    for i in range(num_classes):
        data[f"labels_{i}"] = labels[0][i].item()
    return data        
    

# Example Usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--patch_size', type=int, default=14, help='Learning rate')
    parser.add_argument('--dataset', type=str, default="TB", choices=["TB", "MIMIC_TB", "NIH_TB"], help='Choose dataset: TB, MIMIC_TB, or NIH_TB')
    parser.add_argument('--saliency_dir', type=str, default='', help='Learning rate')
    parser.add_argument('--pred_file', type=str, default='', help='Learning rate')
    parser.add_argument('--checkpoint', type=str, default='', help='checkpoint')
    parser.add_argument('--image_size', type=int, default=14, help='Learning rate')

    args = parser.parse_args()
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    IMG_SIZE = args.image_size
    PATCH_SIZE = args.patch_size
    
    # if args.patch_size == 14:
    #     IMG_SIZE = 518
    #     PATCH_SIZE = 14
    # elif args.patch_size == 16:
    #     IMG_SIZE = 512
    #     PATCH_SIZE = 16    
    # else:
    #     IMG_SIZE = 512
    #     PATCH_SIZE = 32    
    
    # checkpoint_path = "/data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit/lr:0.003_kind-aardvark-8vits16_epoch19.pth"
    checkpoint_path = args.checkpoint # "/data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit/TB_vitB-16_lr:0.03_fast-wave-29vits16_last.pth"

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
    # Explainability with Grad-Attention Rollout
    print("\nGenerating explanations...")
    row_list = []
    
    for image_name, images, labels in tqdm(val_loader):
        # Get a sample image
        sample_image = images.to(device)
        sample_image.requires_grad_(True)
        # Forward pass
        output = model(sample_image)    
        row = save_outputs_preds(output, labels, len(columns))
        
        # print("Sample image: {}, Sample label:{}".format(sample_image.shape, labels))
        # Generate attention rollout
        # attention_rollout = rollout.rollout(sample_image, target_class=int(sample_label.argmax()), device = device)
        # grad_cam = vit_gradcam_on_patches(model, target_neuron, sample_image, resize=(IMG_SIZE,IMG_SIZE), device=device)
        saliency = torch.autograd.grad(output.sum(), sample_image)
        saliency = saliency[0].squeeze(0)
        saliency = saliency.abs().max(dim=0)[0]
        attention_map = (saliency - saliency.min()) / (saliency.max() - saliency.min())
            
        image_name = image_name[0].split("/")[-1]
        row['image_name'] = image_name
        torch.save(attention_map, os.path.join(args.saliency_dir, image_name.rsplit('.', 1)[0]+".pt"))
        row_list.append(row)

    
    df = pd.DataFrame(row_list)
    df.to_csv(args.pred_file)