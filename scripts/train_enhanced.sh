#!/bin/bash

# TS-PDTR training script for medical datasets with DAConv and DGA enhancement
# Training configuration: 36 epochs, LR drop at epoch 30, batch size 16 (4×4)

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

echo "Starting TS-PDTR training with DAConv + DGA enhancement for medical dataset: $coco_path"
echo "Configuration:"
echo "  - Detail-Aware Convolution (DAConv): Enabled"
echo "  - Detail-Guided Attention (DGA): Enabled"
echo "  - Epochs: 36"
echo "  - LR drop at epoch: 30"
echo "  - Batch size: 16 (4 per GPU × 4 GPUs)"
echo "  - Input size: 480×480"
echo "  - Augmentation: Random flip (p=0.5) + Random rotation (p=0.5)"

# Create output directory with timestamp
timestamp=$(date +"%Y%m%d_%H%M%S")
output_dir="logs/TS_PDTR/medical_enhanced_${timestamp}"

# Use 4 GPUs for training (batch size 16 = 4 per GPU × 4 GPUs)
python -m torch.distributed.launch \
    --nproc_per_node=4 \
    --use_env \
    main.py \
    --output_dir $output_dir \
    -c config/TS_PDTR/TS_PDTR_ldpolypvideo.py \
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
        data_aug_scales=[480] \
        data_aug_max_size=480 \
        use_da_conv=True \
        use_dga=True