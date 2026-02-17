import torch
from torch import nn
# from torchvision.models.vision_transformer import VisionTransformer
from vit_model.ViTmodel import VisionTransformer
from tb_dataloader import TBDataset
import wandb

import argparse
# import ssl
# ssl._create_default_https_context = ssl._create_unverified_context  # INSECURE! Use only for testing
from tqdm import tqdm
import os

from tb_mimic_dataloader import TBMimicDataset
from collections import OrderedDict
from tb_nih_dataloader import TBNIHDataset
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.metrics import precision_recall_fscore_support


# IMG_SIZE = 524
# PATCH_SIZE = 16
columns = ['Normal', 'Tuberculosis']
MIMICcolumns = ['Atelectasis', 'Cardiomegaly', 'Consolidation', 'Edema', 'Enlarged Cardiomediastinum', 'Fracture',
                'Lung Lesion', 'Lung Opacity', 'No Finding', 'Pleural Effusion', 'Pleural Other', 'Pneumonia',
                'Pneumothorax', 'Support Devices', 'Tuberculosis']
NIHcolumns = ['Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration', 'Mass', 'Nodule', 'Pneumonia', 
              'Pneumothorax', 'Consolidation', 'Edema', 'Emphysema', 'Fibrosis', 'Pleural_Thickening',
              'Hernia', 'No Finding', 'Tuberculosis']


# def ddp_setup(rank, world_size):
#     """
#     Args:
#         rank: Unique identifier of each process
#         world_size: Total number of processes
#     """
#     os.environ["MASTER_ADDR"] = "localhost"
#     os.environ["MASTER_PORT"] = "12355"
#     torch.cuda.set_device(rank)
#     dist.init_process_group(backend="nccl", rank=rank, world_size=world_size)    

# def cleanup():
#     dist.destroy_process_group()

def clean_load(model, checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    state_dict = checkpoint['state_dict']
    
    # Remove 'module.' prefix from DataParallel
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        name = k[7:] if k.startswith('module.') else k
        new_state_dict[name] = v
    
    model.load_state_dict(new_state_dict, strict=True)
    return model    
    

def multilabel_metrics(y_true, y_pred, column_list, threshold=0.5):
    y_true = y_true.detach().cpu().numpy()
    y_pred = y_pred.detach().cpu().numpy()
    y_pred_binary = (y_pred >= threshold).astype(int)    
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred_binary, average=None)

    roc_auc = roc_auc_score(y_true, y_pred, average=None)
    results = {}

    for i in range(len(column_list)):
        results[column_list[i]+ "_" + "Precision"] = precision[i]
        results[column_list[i]+ "_" + "Recall"] = recall[i]
        results[column_list[i]+ "_" + "F1-score"] = f1[i]
        results[column_list[i]+ "_" + "ROC-AUC"] = roc_auc[i]
    return results


def multilabel_metrics_aggregated(y_true, y_pred_probs, threshold=0.5):

    y_true = y_true.detach().cpu().numpy()
    y_pred_probs = y_pred_probs.detach().cpu().numpy()
    y_pred = (y_pred_probs >= threshold).astype(int)

    results = {
        "precision_micro": precision_score(y_true, y_pred, average="micro"),
        "recall_micro": recall_score(y_true, y_pred, average="micro"),
        "f1_micro": f1_score(y_true, y_pred, average="micro"),

        "precision_macro": precision_score(y_true, y_pred, average="macro"),
        "recall_macro": recall_score(y_true, y_pred, average="macro"),
        "f1_macro": f1_score(y_true, y_pred, average="macro"),

        "roc_auc_micro": roc_auc_score(y_true, y_pred_probs, average="micro"),
        "roc_auc_macro": roc_auc_score(y_true, y_pred_probs, average="macro")
    }

    return results

    
    
def train(device, args):

    # ddp_setup(rank, world_size)
    if args.patch_size == 14:
        IMG_SIZE = 518
        PATCH_SIZE = 14
    elif args.patch_size == 16:
        IMG_SIZE = 512
        PATCH_SIZE = 16    
    else:
        IMG_SIZE = 512
        PATCH_SIZE = 32            
    
    if not args.debug:
        wandb.init(project="tb_cxr", group=args.label, config=args, reinit=True)
        wandb.run.name = f"{args.dataset}_vitB-{PATCH_SIZE}_lr:{args.lr}_wd:{args.weight_decay}" + wandb.run.name
        runname = wandb.run.name
    else:
        runname = "debug"    
 
    # Load model on the correct GPU
    # torch.cuda.set_device(rank)
    if args.dataset=="TB":
        model = VisionTransformer(img_size=IMG_SIZE, n_classes=len(columns),
        patch_size=PATCH_SIZE, embed_dim=768, depth=12, n_heads=12, mlp_ratio=4, qkv_bias=True,
        ).to(device)
    elif args.dataset=="MIMIC_TB":
        model = VisionTransformer(img_size=IMG_SIZE, n_classes=len(MIMICcolumns),
        patch_size=PATCH_SIZE, embed_dim=768, depth=12, n_heads=12, mlp_ratio=4, qkv_bias=True,
        ).to(device)        
    elif args.dataset=="NIH_TB":    
        model = VisionTransformer(img_size=IMG_SIZE, n_classes=len(NIHcolumns),
        patch_size=PATCH_SIZE, embed_dim=768, depth=12, n_heads=12, mlp_ratio=4, qkv_bias=True,
        ).to(device)

    # model.default_cfg = default_cfgs['vit_base_patch14_518']
    print(model)
              
    # model = clean_load(model, args.checkpoint)
    # model = DDP(model, device_ids=[rank])  # Enable DDP
    
    # Use DistributedSampler for data parallelism
    if args.dataset=="TB":
        train_data = TBDataset(columns=columns, split="train", img_size=(IMG_SIZE, IMG_SIZE))
        val_data = TBDataset(columns=columns, split="val", img_size=(IMG_SIZE, IMG_SIZE))
    elif args.dataset=="MIMIC_TB":
        train_data = TBMimicDataset(split="train", img_size=(IMG_SIZE, IMG_SIZE))
        val_data = TBMimicDataset(split="val", img_size=(IMG_SIZE, IMG_SIZE))
    elif args.dataset=="NIH_TB":    
        train_data = TBNIHDataset(split="train", img_size=(IMG_SIZE, IMG_SIZE))
        val_data = TBNIHDataset(split="val", img_size=(IMG_SIZE, IMG_SIZE))
    # train_sampler = torch.utils.data.distributed.DistributedSampler(train_data)
    # val_sampler = torch.utils.data.distributed.DistributedSampler(val_data)

    train_loader = torch.utils.data.DataLoader(
        dataset=train_data,
        batch_size=args.train_batch_size,
        # sampler=train_sampler,
        shuffle=False,
        pin_memory=False,
        num_workers=12
    )
    val_loader = torch.utils.data.DataLoader(
        dataset=val_data,
        batch_size=args.val_batch_size,
        # sampler=val_sampler,
        shuffle=False,
        pin_memory=False,
        num_workers=12
    )

    criterion = nn.BCEWithLogitsLoss()
    
    optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay  # Critical for ViTs
        )
    main_lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs+5, eta_min=args.lr_min
        )
    if args.lr_warmup_epochs > 0:
        if args.lr_warmup_method == "linear":
            warmup_lr_scheduler = torch.optim.lr_scheduler.LinearLR(
                optimizer, start_factor=args.lr_warmup_decay, total_iters=args.lr_warmup_epochs
            )
        lr_scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup_lr_scheduler, main_lr_scheduler], milestones=[args.lr_warmup_epochs]
        )
    else:
        lr_scheduler = main_lr_scheduler
    

    best_acc = 0.0
    for epoch in tqdm(range(args.epoch_start, args.epoch_start + args.epochs)):
        epoch_stats = {}
        train_loss = 0
        train_iterations = 0
        val_loss = 0
        val_iterations = 0
        # cnt = 0
        model.train()
        # train_sampler.set_epoch(epoch)
        for images, labels in tqdm(train_loader):
            images, labels = images.to(device), labels.to(device)
            
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            if args.clip_grad_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), args.clip_grad_norm)
            optimizer.step()
            train_loss += loss
            train_iterations += 1
        epoch_stats['train_loss'] = train_loss/train_iterations

        # Validation
        model.eval()
        correct = 0
        y_true = []
        y_pred_probs = []
        with torch.no_grad():
            # cnt = 0
            for images, labels in tqdm(val_loader):
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                val_loss += loss
                val_iterations += 1
                probs = torch.sigmoid(outputs)
                preds = (probs > 0.5).float()
                accuracy = (preds == labels).float().mean().item()
                correct += accuracy
                y_true.append(labels.detach().cpu())
                y_pred_probs.append(probs.detach().cpu())      
        lr_scheduler.step()

        epoch_stats['val_loss'] = val_loss/val_iterations    

        val_acc = 100 * correct / val_iterations
        print(f'[Epoch {epoch}, Val Acc: {100 * correct / val_iterations:.2f}%')
        epoch_stats['val_accuracy'] = val_acc

        y_true = torch.cat(y_true, dim=0)
        y_pred_probs = torch.cat(y_pred_probs, dim=0)
        val_metrics = multilabel_metrics_aggregated(y_true, y_pred_probs, threshold=0.5)
        if args.dataset=="TB":
            column_list =  columns       
        elif args.dataset=="MIMIC_TB":
            column_list = MIMICcolumns
        elif args.dataset=="NIH_TB":  
            column_list = NIHcolumns  
        classwise_val_metric = multilabel_metrics(y_true, y_pred_probs, column_list, threshold=0.5)   
        epoch_stats |= val_metrics
        epoch_stats |= classwise_val_metric

        if not args.debug:
            if not args.save_last_checkpoint_only:
                best_acc = val_acc
                torch.save({
                        "state_dict": model.state_dict(),
                        "config": {"img_size": IMG_SIZE, "epoch": epoch}  # Save config too
                    }, os.path.join(args.model_folder, runname +"vits16_epoch"+ str(epoch) + ".pth"))
            wandb.log(epoch_stats, step=epoch)

    if not args.debug:            
        torch.save({
                    "state_dict": model.state_dict(),
                    "config": {"img_size": IMG_SIZE, "epoch": epoch}  # Save config too
                }, os.path.join(args.model_folder, runname +"vits16_last.pth"))
                
    # cleanup()

    

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--patch_size', type=int, default=16, help='Learning rate')
    parser.add_argument('--dataset', type=str, default="TB", choices=["TB", "MIMIC_TB", "NIH_TB"], help='Choose dataset: TB, MIMIC_TB, or NIH_TB')
    parser.add_argument('--save_last_checkpoint_only', action='store_true', help='Debug mode: disables wandb.')

    parser.add_argument('--lr', type=float, default=.003, help='Learning rate')
    parser.add_argument('--label', type=str, default="tb_cxr", help='Wandb label')
    parser.add_argument('--debug', action='store_true', help='Debug mode: disables wandb.')
    parser.add_argument('--n_runs', type=int, default=1, help='Number of experiment repetitions.')
    parser.add_argument('--epoch_start', type=int, default=0, help='Starting epoch.')
    parser.add_argument('--epochs', type=int, default=20, help='Number of epochs.')
    parser.add_argument('--train_batch_size', type=int, default=24, help='Batch size')
    parser.add_argument('--val_batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--model_folder', type=str, default='/data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit/', help='Model folder')
    parser.add_argument('--checkpoint', type=str, default='', help='Model folder')
    parser.add_argument("--world_size", type=int, default=torch.cuda.device_count())

    parser.add_argument("--lr-warmup-epochs", default=3, type=int, help="the number of epochs to warmup (default: 0)")
    parser.add_argument("--lr-min", default=0.0, type=float, help="minimum lr of lr schedule (default: 0.0)")
    parser.add_argument("--clip-grad-norm", default=1, type=float, help="the maximum gradient norm (default None)")
    parser.add_argument(
        "--wd",
        "--weight-decay",
        default=.3,
        type=float,
        metavar="W",
        help="weight decay (default: 1e-4)",
        dest="weight_decay",
    )
    parser.add_argument("--lr-warmup-method", default="linear", type=str, help="the warmup method (default: constant)")
    parser.add_argument("--lr-warmup-decay", default=0.033, type=float, help="the decay for lr")
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train(device, args)
    # world_size = torch.cuda.device_count()
    # mp.spawn(
    #     train,
    #     args=(world_size, args),
    #     nprocs=world_size,
    #     join=True
    # )

