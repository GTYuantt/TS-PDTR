#!/bin/bash

# TS-PDTR training script for medical datasets with Swin-L backbone
# Training configuration: 36 epochs, LR drop at epoch 30, batch size 16 (4×4)
# 5-scale features, 4-level DGA enhancement, 720×720 input size

coco_path=$1

if [ -z "$coco_path" ]; then
    echo "Usage: $0 /path/to/medical/dataset"
    echo "Example: $0 /data/ldpolypvideo"
    exit 1
fi

if [ ! -d "$coco_path" ]; then
    echo "Error: Dataset path $coco_path does not exist"
    exit 1
fi

echo "Starting TS-PDTR training with Swin-L backbone for medical dataset: $coco_path"
echo "Configuration:"
echo "  - Backbone: Swin-L (384×384 pretraining)"
echo "  - Detail-Aware Convolution (DAConv): Enabled"
echo "  - Detail-Guided Attention (DGA): Enabled (4 levels)"
echo "  - Feature scales: 5 levels [0,1,2,3]"
echo "  - Epochs: 36"
echo "  - LR drop at epoch: 30"
echo "  - Batch size: 16 (4 per GPU × 4 GPUs)"
echo "  - Input size: 720×720"
echo "  - Augmentation: Random flip (p=0.5) + Random rotation (p=0.5)"

# Create output directory with timestamp
timestamp=$(date +"%Y%m%d_%H%M%S")
output_dir="logs/TS_PDTR/medical_swin_${timestamp}"

# Use 4 GPUs for training (batch size 16 = 4 per GPU × 4 GPUs)
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    --use_env \
    main.py \
    --output_dir $output_dir \
    -c configs/medical_swin.py \
    --coco_path $coco_path \
    --batch_size 4 \
    --epochs 36 \
    --lr_drop 30 \
    --options \
        dn_scalar=100 \
        embed_init_tgt=TRUE \
        dn_label_coef=1.0 \
        dn_bbox_coef=1.0 \
        use_ema=False \
        dn_box_noise_scale=1.0 \
        data_aug_scales=[720] \
        data_aug_max_size=720 \
        use_da_conv=True \
        use_dga=True