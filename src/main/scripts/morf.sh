python3  -m src.main.explanations.morf_512 --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/grad_attn/ \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/16_518_MIMIC_TB_3e-05_5/best_model/pytorch_model.bin

python3  -m src.main.explanations.morf_512 --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/grad_cam/ \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/16_518_MIMIC_TB_3e-05_5/best_model/pytorch_model.bin

python3  -m src.main.explanations.morf_512 --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/legrad/ \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/16_518_MIMIC_TB_3e-05_5/best_model/pytorch_model.bin

python3  -m src.main.explanations.morf_512 --patch_size 16 --dataset MIMIC_TB --image_size 518\
    --saliency_dir /data3/scratch/rajiv/mariamma/mimic_cxr/tb/vitb_16/original/saliency/ \
    --checkpoint /data3/scratch/rajiv/mariamma/mimic_cxr/tb/checkpoints/16_518_MIMIC_TB_3e-05_5/best_model/pytorch_model.bin

