python3  -m src.main.explanations.legrad --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/legrad/ \
    --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/legrad_tb.csv \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/16_518_MIMIC_TB_3e-05_5/best_model/pytorch_model.bin

python3  -m src.main.explanations.saliency --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/saliency/ \
    --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/saliency_tb.csv \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/16_518_MIMIC_TB_3e-05_5/best_model/pytorch_model.bin

python3  -m src.main.explanations.grad_attn --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/grad_attn/ \
    --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/grad_attn_tb.csv \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/16_518_MIMIC_TB_3e-05_5/best_model/pytorch_model.bin

python3  -m src.main.explanations.gradcam --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/grad_cam/ \
    --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/grad_cam_tb.csv \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/16_518_MIMIC_TB_3e-05_5/best_model/pytorch_model.bin



python3  -m src.main.explanations.legrad --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_32/original/legrad/ \
    --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_32/original/legrad_tb.csv \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/32_518_MIMIC_TB_3e-05_5/checkpoint-15005/pytorch_model.bin

python3  -m src.main.explanations.saliency --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_32/original/saliency/ \
    --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_32/original/saliency_tb.csv \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/32_518_MIMIC_TB_3e-05_5/checkpoint-15005/pytorch_model.bin

python3  -m src.main.explanations.grad_attn --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_32/original/grad_attn/ \
    --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_32/original/grad_attn_tb.csv \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/32_518_MIMIC_TB_3e-05_5/checkpoint-15005/pytorch_model.bin

python3  -m src.main.explanations.gradcam --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_32/original/grad_cam/ \
    --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_32/original/grad_cam_tb.csv \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/32_518_MIMIC_TB_3e-05_5/checkpoint-15005/pytorch_model.bin



# python3  -m src.main.explanations.grad_attn --patch_size 14 --dataset TB \
#     --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_14/grad_attn/ \
#     --pred_file /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_14/grad_attn_tb.csv \
#     --checkpoint /data8/rajiv/mariamma/checkpoints/vit_checkpoints/tb_vit/lr:0.003_kind-aardvark-8vits16_epoch19.pth

                      