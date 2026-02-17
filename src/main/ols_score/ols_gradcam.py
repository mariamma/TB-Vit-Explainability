import torch
from torch.utils.data import DataLoader
import numpy as np
from vit_model.ViTmodel import VisionTransformer
from tb_vit.tb_dataloader import TBDataset
from ..tb_vit.tb_mimic_dataloader import TBMimicDataset
from collections import OrderedDict
from tqdm import tqdm
import argparse
import os
import pandas as pd
import math
import torch.nn.functional as F
from lung_segmentation import segmentation_func,PretrainedUNet
from skimage.transform import resize
import cv2

TB_columns = ['Normal', 'Tuberculosis']
TB_MIMIColumns = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema','Enlarged Cardiomediastinum',
    'Fracture','Lung Lesion','Lung Opacity','No Finding','Pleural Effusion',
    'Pleural Other','Pneumonia','Pneumothorax','Support Devices','Tuberculosis'
]

class ActivationsAndGradients:
    """Store activations and gradients for a tensor via hooks."""
    def __init__(self, module):
        self.activations = None
        self.gradients = None
        self.handle_forward = module.register_forward_hook(self._save_activations)

    def _save_activations(self, module, inp, out):
        # out is (B, N, C) for final norm
        # detach a clone so forward pass isn't affected
        self.activations = out
        # register hook on that activation tensor to save grad during backward
        def _save_grad(grad):
            self.gradients = grad
        out.register_hook(_save_grad)
        
    def close(self):
        self.handle_forward.remove()
        self.activations = None
        self.gradients = None
        

def save_outputs_preds(logits, labels, num_classes):
        probs = torch.sigmoid(logits)
        all_outputs = probs.cpu().detach().numpy()
        # print("all_outputs:", all_outputs)
        all_preds = (all_outputs > 0.5).astype(int)
        data = {}
        # print("num_classes:", num_classes)
        # create columns output_0 ... output_N
        for i in range(num_classes):
            data[f"output_{i}"] = [out[i] for out in all_outputs]

        # create columns pred_0 ... pred_N
        for i in range(num_classes):
            data[f"labels_{i}"] = [pred[i] for pred in labels]
        return data     

def load_segmentation_model(model_path):  
    device = ("cuda" if torch.cuda.is_available() else "cpu")
    segmentation_model = torch.load(model_path, weights_only=False)
    segmentation_model.to(device)
    segmentation_model.eval()
    return (segmentation_model, device)


# ---------- Method A: Grad-CAM on final patch embeddings ----------
def vit_gradcam_on_patches(model, target_neuron, input_tensor, labels, num_classes, target_class=None, resize=(224,224), device=None):
    """
    Compute Grad-CAM style heatmap using gradients w.r.t final patch embeddings.
    Args:
        model: ViT model. Must produce logits and have a final LayerNorm/embedding we can hook.
        input_tensor: (1, C, H, W)
        target_class: class index (int) or None -> predicted class
        resize: output size for upsampled heatmap
    Returns:
        heatmap (H_out, W_out) numpy array in [0,1]
    """
    if device is None:
        device = next(model.parameters()).device
    model.eval()
    input_tensor = input_tensor.to(device)

    # 1) Hook final LayerNorm output (after all transformer blocks and before head)
    #    You must adapt the module path depending on your model implementation.
    #    For the sample VisionTransformerSimple earlier, `model.norm` is the final LayerNorm.
    activations_grad = ActivationsAndGradients(target_neuron)

    # 2) Forward
    logits = model(input_tensor)  # (1, num_classes)
    probs = torch.sigmoid(logits)
    all_preds = (probs > 0.5).int()
    target_class = all_preds
    print("Target class: ", target_class)
    # if target_class is None:
    #     target_class = int(logits.argmax(dim=1).item())

    row = save_outputs_preds(logits, labels, num_classes)    

    # 3) Backprop from target logit
    model.zero_grad()
    # score = logits[0, target_class]
    target_index = target_class.nonzero(as_tuple=True)[1]
    score = logits[0, target_index]
    score = score.sum() 
    score.backward(retain_graph=True)

    # 4) Get activations and gradients
    acts = activations_grad.activations  # (1, N, C)
    grads = activations_grad.gradients   # (1, N, C)
    if acts is None or grads is None:
        activations_grad.close()
        raise RuntimeError("Activations or gradients not captured. Check hook placement.")

    # remove CLS token
    acts_patches = acts[:, 1:, :]   # (1, P, C)
    grads_patches = grads[:, 1:, :] # (1, P, C)

    # 5) Compute importance weights per patch: average grads over channel dim (classic Grad-CAM)
    #    careful: compute mean over channel dimension (C)
    weights = grads_patches.mean(dim=-1, keepdim=False)  # (1, P)
    # print("Weights: ", weights.shape)
    # print("acts_patches: ", acts_patches.shape, acts_patches.norm(dim=-1).shape)

    # 6) Weighted combination: dot product weights with activations across channel dim
    #    cam_patches shape: (P,)
    cam_patches = (weights * acts_patches.norm(dim=-1)).squeeze(0)  # alternative: do sum(weights * acts_patches) over channels
    # Alternative (more direct Grad-CAM): sum over channels of (weights_channel * activation_channel)
    # weights_channel = grads_patches.mean(dim=1) would be different shape; above is patch-level scalar weight.
    # If you want channel-wise weights:
    #   weights_ch = grads_patches.mean(dim=1) # (1,C) WRONG dims for patch-wise approach
    # Simpler robust approach used here: patch scalar weight times activation magnitude.

    cam_patches = cam_patches.detach().cpu()  # (P,)

    # 7) reshape patches into grid
    P = cam_patches.shape[0]
    g = int(math.sqrt(P))
    cam_grid = cam_patches.reshape(g, g)

    # # 8) Upsample to image resolution
    # cam_grid = np.maximum(cam_grid, 0)
    # cam_grid = cam_grid - cam_grid.min()
    # if cam_grid.max() > 0:
    #     cam_grid = cam_grid / (cam_grid.max() + 1e-9)
    # use torch interpolate for smoother result
    # cam_tensor = torch.tensor(cam_grid).unsqueeze(0).unsqueeze(0)  # (1,1,g,g)
    # cam_upsampled = F.interpolate(cam_tensor.float(), size=resize, mode='bilinear', align_corners=False)
    # cam_upsampled = cam_upsampled.squeeze().numpy()
    # final normalize
    cam_upsampled = cam_grid
    cam_upsampled = (cam_upsampled - cam_upsampled.min()) / (cam_upsampled.max() - cam_upsampled.min() + 1e-9)

    activations_grad.close()
    return cam_upsampled, row

   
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

    parser.add_argument('--ols_file', type=str, default='', help='Learning rate')
    parser.add_argument('--checkpoint', type=str, default='/data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit/lr:0.003_kind-aardvark-8vits16_epoch19.pth', help='Model folder')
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
    
    row_list = []    
    
    for image_name, images, labels in tqdm(val_loader):
        # Get a sample image
        sample_image = images
        
        # print("Sample image: {}, Sample label:{}".format(sample_image.shape, sample_label))
        # Generate attention rollout
        target_neuron = model.blocks[-2].norm2
        attention_map, row = vit_gradcam_on_patches(model, target_neuron, sample_image, labels, num_classes=len(columns) ,resize=(IMG_SIZE,IMG_SIZE), device=device)
        attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
        attention_map = cv2.resize(attention_map.cpu().numpy(), (IMG_SIZE, IMG_SIZE))

        ols_img = ols_score(image_name[0], segmentation_model, device, IMG_SIZE, attention_map)        
        image_name = image_name[0].split("/")[-1]
        row['image_name'] = image_name
        row.update(ols_img)
        
        row_list.append(row)    

    # Cleanup hooks
    df = pd.DataFrame(row_list)
    df.to_csv(args.ols_file)