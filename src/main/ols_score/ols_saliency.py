import torch

import numpy as np
from lung_segmentation import segmentation_func, PretrainedUNet
from skimage.transform import resize
import pandas as pd

import argparse
from tqdm import tqdm

from torch.utils.data import DataLoader
from vit_model.ViTmodel import VisionTransformer
from tb_vit.tb_dataloader import TBDataset
from ..tb_vit.tb_mimic_dataloader import TBMimicDataset
from collections import OrderedDict

TB_columns = ['Normal', 'Tuberculosis']
TB_MIMIColumns = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema','Enlarged Cardiomediastinum',
    'Fracture','Lung Lesion','Lung Opacity','No Finding','Pleural Effusion',
    'Pleural Other','Pneumonia','Pneumothorax','Support Devices','Tuberculosis'
]

def saliency(logits, predicted_class_idx, inputs):
    grad = torch.autograd.grad(logits[0][predicted_class_idx], inputs, retain_graph=True)
    return grad[0].detach().cpu()


def load_segmentation_model(model_path):  
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    segmentation_model = torch.load(model_path, weights_only=False)
    segmentation_model.to(device)
    segmentation_model.eval()
    return (segmentation_model, device)


def ols_score(image_name, segmentation_model, device, image_size, heatmap_hr):
    row={}
    lung_region = segmentation_func(image_name,segmentation_model,device)
    lung_region = resize(lung_region, (image_size, image_size))
    heatmap_hr = heatmap_hr.cpu().numpy()

    for threshold in [0, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9]:
        dice_hr = (np.sum((heatmap_hr>threshold)*(lung_region>0))/(np.sum(heatmap_hr>threshold)+0.0000001))
        row['HR_Score_' + str(threshold)] = dice_hr
        
    return row



def clean_load(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    new_state_dict = {k.replace("model.", ""): v for k, v in checkpoint.items()}
    model.load_state_dict(new_state_dict)
    
    # state_dict = checkpoint['state_dict']
    # new_state_dict = OrderedDict()
    # for k, v in state_dict.items():
    #     name = k[7:] if k.startswith('module.') else k
    #     new_state_dict[name] = v
    
    # model.load_state_dict(new_state_dict, strict=True)
    return model


def explianbility(args):
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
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
    
    model = clean_load(model, args.checkpoint)

    model_path = '/data5/home/rajivporana/mariamma/Mimic_vit/lung_segmentation.pt'
    segmentation_model, device = load_segmentation_model(model_path) 
    row_list = []

    for image_name, images, labels in tqdm(val_loader):
        row={}
        sample_image = images.to(device)
        sample_image.requires_grad_(True)
        # Forward pass
        output = model(sample_image)    
        
        saliency = torch.autograd.grad(output.sum(), sample_image)
        saliency = saliency[0].squeeze(0)
        saliency = saliency.abs().max(dim=0)[0]
        attention_map = (saliency - saliency.min()) / (saliency.max() - saliency.min())
            
        ols_img = ols_score(image_name[0], segmentation_model, device, IMG_SIZE, attention_map)        
        image_name = image_name[0].split("/")[-1]
        row['image_name'] = image_name

        row.update(ols_img)
        row_list.append(row)

    df = pd.DataFrame(row_list)
    df.to_csv(args.ols_file)
        
       

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--val_batch_size', type=int, default=1, help='Batch size')
    parser.add_argument('--checkpoint', type=str, default='/data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit/lr:0.003_kind-aardvark-8vits16_epoch19.pth', help='Model folder')
    parser.add_argument('--patch_size', type=int, default=14, help='Learning rate')
    parser.add_argument('--dataset', type=str, default="TB", choices=["TB", "MIMIC_TB", "NIH_TB"], help='Choose dataset: TB, MIMIC_TB, or NIH_TB')
    parser.add_argument('--ols_file', type=str, default='', help='Learning rate')

    args = parser.parse_args()
    explianbility(args)


main()
