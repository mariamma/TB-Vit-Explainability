import torch
from torch.utils.data import DataLoader
import numpy as np
from ..vit_model.ViTmodel import VisionTransformer
from ..tb_vit.tb_dataloader import TBDataset
from ..tb_vit.tb_mimic_dataloader import TBMimicDataset
from collections import OrderedDict
from tqdm import tqdm
import argparse
import os
import pandas as pd

TB_columns = ['Normal', 'Tuberculosis']
TB_MIMIColumns = [
    'Atelectasis','Cardiomegaly','Consolidation','Edema','Enlarged Cardiomediastinum',
    'Fracture','Lung Lesion','Lung Opacity','No Finding','Pleural Effusion',
    'Pleural Other','Pneumonia','Pneumothorax','Support Devices','Tuberculosis'
]

class LeGrad:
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
            data[f"labels_{i}"] = [pred[i] for pred in labels]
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
        target_index = target_class.nonzero(as_tuple=True)[1]
        one_hot[0, target_index] = 1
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
    
            # print("Gradient len :{} and shape :{} ".format(len(self.gradients), self.gradients[0].shape))
            rollout_full = torch.zeros(self.gradients[0].shape[-1]).to(device=device)
            for l, (attention, grad) in enumerate(zip(self.attention_weights, self.gradients)):
                rollout_result = torch.zeros(self.gradients[0].shape[-1]).to(device=device)
                # print("Grad: ", grad.shape)
                for h in range(grad.shape[1]):
                    for i in range(grad.shape[2]):
                        rollout_result += torch.clamp(grad[0][h][i], min=0)
                rollout_full += 1/(grad.shape[1] * grad.shape[2]) * rollout_result

            # print("Rollout shape :", rollout_full.shape)
            rollout_full= rollout_full[1:]
            
        return rollout_full, row
            

    def remove_hooks(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks = []    


# Visualization Function
# def visualize_attention(image, attention_rollout, patch_size=16, img_size=224):
#     # Reshape attention to 2D
#     print("Attention rollout shape: ", attention_rollout.shape)
#     n_patches = int(np.sqrt(attention_rollout.shape[0]))
#     attention_map = attention_rollout.reshape(n_patches, n_patches).cpu().numpy()
    
#     # Resize attention map to original image size
#     attention_map = cv2.resize(attention_map, (img_size, img_size))
    
#     # Normalize
#     attention_map = (attention_map - attention_map.min()) / (attention_map.max() - attention_map.min())
    
#     # Convert image
#     if isinstance(image, torch.Tensor):
#         image = image.squeeze(0).permute(1, 2, 0).cpu().numpy()
#         image = (image - image.min()) / (image.max() - image.min())
    
#     # Create heatmap
#     heatmap = cv2.applyColorMap(np.uint8(255 * attention_map), cv2.COLORMAP_JET)
#     heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)  # OpenCV uses BGR
#     heatmap = np.float32(heatmap) / 255
    
#     # Superimpose
#     superimposed = heatmap * 0.4 + image * 0.6
    
#     # Plot
#     fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
#     axes[0].imshow(image)
#     axes[0].set_title('Original Image')
#     axes[0].axis('off')
    
#     axes[1].imshow(attention_map, cmap='hot')
#     axes[1].set_title('Attention Map')
#     axes[1].axis('off')
    
#     axes[2].imshow(superimposed)
#     axes[2].set_title('Superimposed')
#     axes[2].axis('off')
    
#     plt.tight_layout()
#     plt.show()
    
#     return attention_map, superimposed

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
    # Initialize Grad-Attention Rollout
    rollout = LeGrad(model, columns=TB_columns)
    row_list = []    
    
    for image_name, images, labels in tqdm(val_loader):
        # Get a sample image
        sample_image = images.to(device)
        
        # print("Sample image: {}, Sample label:{}".format(sample_image.shape, sample_label))
        # Generate attention rollout
        attention_rollout, row = rollout.rollout(sample_image, labels, device = device)
        n_patches = int(np.sqrt(attention_rollout.shape[0]))
        attention_map = attention_rollout.reshape(n_patches, n_patches).cpu()
    
        image_name = image_name[0].split("/")[-1]
        row['image_name'] = image_name
        torch.save(attention_map, os.path.join(args.saliency_dir, image_name.rsplit('.', 1)[0]+".pt"))
        
        row_list.append(row)

        # loaded_map = torch.load(os.path.join(args.saliency_dir, image_name.rsplit('.', 1)[0]+".pt"))
        # print("Loaded map: ", loaded_map.shape)
    # # Visualize results
    # original_image = sample_image.squeeze(0).cpu()
    # attention_map, superimposed = visualize_attention(original_image, attention_rollout, img_size=IMG_SIZE)
    
    # Cleanup hooks
    rollout.remove_hooks()
    df = pd.DataFrame(row_list)
    df.to_csv(args.pred_file)