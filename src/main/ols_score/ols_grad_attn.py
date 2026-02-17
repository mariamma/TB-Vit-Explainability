import torch
from torch.utils.data import DataLoader
import numpy as np
from vit_model.ViTmodel import VisionTransformer
from tb_vit.tb_dataloader import TBDataset
from tb_vit.tb_mimic_dataloader import TBMimicDataset
from collections import OrderedDict
from tqdm import tqdm
import argparse
import os
import pandas as pd
from lung_segmentation import segmentation_func,PretrainedUNet
from skimage.transform import resize
import torch.nn.functional as F
import cv2

TB_columns = ['Normal', 'Tuberculosis']
TB_MIMIColumns = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema','Enlarged Cardiomediastinum',
    'Fracture','Lung Lesion','Lung Opacity','No Finding','Pleural Effusion',
    'Pleural Other','Pneumonia','Pneumothorax','Support Devices','Tuberculosis'
]


# Grad-Attention Rollout Implementation
class GradAttentionRollout:
    def __init__(self, model, columns, attention_layer_name='attn'):
        self.model = model
        self.attention_layer_name = attention_layer_name
        self.attention_weights = []
        self.gradients = []
        
        self.hooks = []
        self.register_hooks()
        self.columns = columns
    
    def register_hooks(self):
        self.remove_hooks()
        for name, module in self.model.named_modules():
            if 'attn' in name.lower() and hasattr(module, 'attn_weights'):
                self.hooks.append(module.register_forward_hook(self.save_attention_hook))
            
    
    def save_attention_hook(self, module, input, output):
        if hasattr(module, 'attn_weights') and module.attn_weights is not None:
            # Save attention weights
            # print("Attention weights: ", module.attn_weights.shape)
            self.attention_weights.append(module.attn_weights.detach().clone())
            
            # Register hook on the attention weights tensor for gradients
            module.attn_weights.retain_grad()
            # We'll collect gradients after backward pass
    
    def save_gradient_hook(self, module, grad_input, grad_output):
        """Save gradients from attention modules"""
        # This hook captures gradients from the attention module output
        if len(self.gradients) < len(self.attention_weights):
            # We need to match gradients to attention weights
            pass

    def save_outputs_preds(self, logits, labels, num_classes):
        probs = torch.sigmoid(logits)
        all_outputs = probs.cpu().detach().numpy()
        # print("all_outputs:", all_outputs)
        all_preds = (all_outputs > 0.5).astype(int)
        data = {}
        # print("num_classes:", num_classes)
        # create columns output_0 ... output_N
        for i in range(num_classes):
            data[f"output_{i}"] = [out[i] for out in all_preds]

        # create columns pred_0 ... pred_N
        for i in range(num_classes):
            data[f"label_{i}"] = [pred[i] for pred in labels]
        return data     

    
    def rollout(self, input_tensor, labels, target_class=None, device=None):
        self.attention_weights = []
        self.gradients = []
        
        # Forward pass
        output = self.model(input_tensor)

        num_classes = len(self.columns)
        row = self.save_outputs_preds(output, labels, num_classes)
        
        # if target_class is None:
        #     target_class = output.argmax(dim=1)
        probs = torch.sigmoid(output)
        all_preds = (probs > 0.5).int()
        target_class = all_preds
        
        # Backward pass
        self.model.zero_grad()
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot, retain_graph=True)

        # Now collect gradients from attention weights
        for module_name, module in self.model.named_modules():
            if 'attn' in module_name.lower() and hasattr(module, 'attn_weights'):
                if module.attn_weights is not None and module.attn_weights.grad is not None:
                    self.gradients.append(module.attn_weights.grad.clone())
        
        # Compute rollout
        with torch.no_grad():
            num_blocks = len(self.attention_weights)
            # print("Attention weights length:{}".format(num_blocks))
            rollout_result = torch.eye(self.attention_weights[0].shape[-1]).to(device=device)
            # print("Gradient len :{} and shape :{} ".format(len(self.gradients), self.gradients[0].shape))
            
            for i, (attention, grad) in enumerate(zip(self.attention_weights, self.gradients)):
                # Grad-CAM like weighting
                # weights = grad.mean(dim=(1, 2), keepdim=True)  # Average over heads and tokens
                weights = grad.abs().mean(dim=(2, 3))
                weights = weights.unsqueeze(-1).unsqueeze(-1)
                # print("Attention:{}, weights:{}".format(attention.shape, weights.shape))
                cam = attention * weights
                cam = cam.clamp(min=0).mean(dim=1)  # Average over heads
                
                # Add residual connection
                cam = cam + torch.eye(cam.shape[-1]).to(cam.device)
                # cam = cam / cam.sum(dim=-1, keepdim=True)
                cam = cam / cam.sum()
                
                rollout_result = torch.matmul(cam, rollout_result)    
            
        return rollout_result[0, 0, 1:], row  # Remove CLS token, focus on patches
    
    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []    



def clean_load(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    new_state_dict = {k.replace("model.", ""): v for k, v in checkpoint.items()}
    model.load_state_dict(new_state_dict)
    # state_dict = checkpoint['state_dict']
    
    # Remove 'module.' prefix from DataParallel
    # new_state_dict = OrderedDict()
    # for k, v in state_dict.items():
    #     name = k[7:] if k.startswith('module.') else k
    #     new_state_dict[name] = v
    
    # model.load_state_dict(new_state_dict, strict=True)
    return model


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
    heatmap_hr = heatmap_hr

    for threshold in [0, 0.2, 0.3, 0.4, 0.5, 0.7, 0.8, 0.9]:
        dice_hr = (np.sum((heatmap_hr>threshold)*(lung_region>0))/(np.sum(heatmap_hr>threshold)+0.0000001))
        row['HR_Score_' + str(threshold)] = dice_hr
        
    return row


# Example Usage
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--patch_size', type=int, default=14, help='Learning rate')
    parser.add_argument('--dataset', type=str, default="TB", choices=["TB", "MIMIC_TB", "NIH_TB"], help='Choose dataset: TB, MIMIC_TB, or NIH_TB')
    parser.add_argument('--ols_file', type=str, default='', help='OLS file')
    parser.add_argument('--checkpoint', type=str, default='/data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit/lr:0.003_kind-aardvark-8vits16_epoch19.pth', help='Model folder')
    parser.add_argument('--image_size', type=int, default=518, help='Image size')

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

    # Explainability with Grad-Attention Rollout
    print("\nGenerating explanations...")
    # Initialize Grad-Attention Rollout
    rollout = GradAttentionRollout(model, columns=TB_columns)
    row_list = []    
    
    for image_name, images, labels in tqdm(val_loader):
        # Get a sample image
        sample_image = images.to(device)
        
        # print("Sample image: {}, Sample label:{}".format(sample_image.shape, sample_label))
        # Generate attention rollout
        attention_rollout, row = rollout.rollout(sample_image, labels, device = device)
        n_patches = int(np.sqrt(attention_rollout.shape[0]))
        attention_map = attention_rollout.reshape(n_patches, n_patches).cpu()
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
        
        attention_map = cv2.resize(attention_map.cpu().numpy(), (IMG_SIZE, IMG_SIZE))
        ols_img = ols_score(image_name[0], segmentation_model, device, IMG_SIZE, attention_map)        
        image_name = image_name[0].split("/")[-1]
        row['image_name'] = image_name
        
        row_list.append(row)

    # Cleanup hooks
    rollout.remove_hooks()
    df = pd.DataFrame(row_list)
    df.to_csv(args.pred_file)