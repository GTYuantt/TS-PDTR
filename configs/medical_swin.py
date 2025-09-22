# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

# TS-PDTR Medical Dataset Configuration with Swin-L Backbone
# Standalone configuration for medical datasets

# Model Configuration
modelname = 'ts_pdtr'
num_classes = 91  # Will be updated for medical datasets
frozen_weights = None

# Backbone Configuration
backbone = 'swin_L_384_22k'  # Swin-L with 384x384 pretraining
use_checkpoint = True  # Enable checkpointing for Swin
dilation = False
position_embedding = 'sine'
pe_temperatureH = 20
pe_temperatureW = 20
return_interm_indices = [0, 1, 2, 3]  # 5 scale features: [0,1,2,3]
backbone_freeze_keywords = None

# Two-stream backbone settings
two_stream_backbone = True
flow_channels = 8  # 2*L, where L is number of stacked flow frames (L=4 by default)
flow_stack_length = 4  # Number of flow frames to stack (L parameter)
flow_suffix = '.flo'  # Flow file suffix (.flo files)

# Detail enhancement modules
use_da_conv = True  # Enable Detail-Aware Convolution
use_dga = True      # Enable Detail-Guided Attention

# Flow fusion encoder settings
flow_fusion_encoder = True

# Transformer Configuration
enc_layers = 6
dec_layers = 6
unic_layers = 0
pre_norm = False
dim_feedforward = 2048
hidden_dim = 256
dropout = 0.0
nheads = 8
num_queries = 900
query_dim = 4
num_patterns = 0
pdetr3_bbox_embed_diff_each_layer = False
pdetr3_refHW = -1
random_refpoints_xy = False
fix_refpoints_hw = -1
dabdetr_yolo_like_anchor_update = False
dabdetr_deformable_encoder = False
dabdetr_decoder_layer = 0
dabdetr_two_stage = False
dabdetr_two_stage_num = 0

# Deformable attention settings
deformable_encoder = True
deformable_decoder = True
num_feature_levels = 5  # 5 feature levels for 5 scale features
enc_n_points = 4
dec_n_points = 4

# Loss settings
two_stage_type = 'standard'
box_attn_type = 'roi_align'
dec_layer_number = None
num_group = 100
dn_number = 100
dn_box_noise_scale = 0.4
dn_label_noise_ratio = 0.2
dn_label_coef = 1.0
dn_bbox_coef = 1.0
dn_labelbook_size = 91

# Transformer settings
transformer_activation = 'relu'
bbox_embed_diff_each_layer = False
check_det = False

# Matcher settings
matcher_type = 'HungarianMatcher'
set_cost_class = 1.0
set_cost_bbox = 5.0
set_cost_giou = 2.0

# Loss coefficients
cls_loss_coef = 1.0
bbox_loss_coef = 5.0
giou_loss_coef = 2.0
enc_loss_coef = 1.0
interm_loss_coef = 1.0
no_interm_box_loss = False

# Focal loss settings
focal_alpha = 0.25

# Two-stage settings
two_stage_bbox_embed_share = False
two_stage_class_embed_share = False
two_stage_learn_wh = False
two_stage_default_hw = 0.05
two_stage_keep_all_tokens = False

# Decoder settings
decoder_sa_type = 'sa'
module_seq = ['sa', 'ca', 'ffn']

# Embeddings
e_embed_type = 'gt_pred'
use_detached_boxes_dec_out = False

# Flow fusion specific settings
flow_cross_attention = True
flow_loss_coef = 1.0  # Coefficient for flow-related losses

# Optimizer settings
optimizer = 'adamw'
lr_drop_epochs = [30]  # Learning rate drops at epoch 30
lr = 0.0001
lr_backbone = 1e-05
lr_linear_proj_mult = 0.1
weight_decay = 0.0001

# Augmentation settings - 720x720 input size for medical datasets
strong_aug = False
masks = False
fix_size = False
data_aug_scales = [720]  # Input size 720x720
data_aug_max_size = 720
coco_aug = False
prob_first_item = 0.0
prob_random_item = 0.0
prob_last_item = 0.8
prob_stop_sign = 0.2

# Medical dataset specific settings
# Random flip (p=0.5) + Random rotation (p=0.5) as specified
random_flip_prob = 0.5
random_rotation_prob = 0.5

# Training schedule
batch_size = 16  # Total batch size: 4 per GPU × 4 GPUs = 16
epochs = 36  # Total training epochs
lr_drop = 30  # Learning rate drop at epoch 30
save_checkpoint_interval = 1
clip_max_norm = 0.1
onecyclelr = False
multi_step_lr = False
lr_drop_list = [33, 45]

# Miscellaneous
debug = False