# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Flow Fusion Encoder (FFE) for TS-PDTR.
Adds flow cross attention to DINO's DeformableTransformerEncoder.
"""

import copy
import torch
from torch import nn, Tensor
from typing import Optional

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from ops.ops.modules import MSDeformAttn
from models.utils import _get_activation_fn


class FlowCrossAttention(nn.Module):
    """Flow cross attention module for fusing RGB and flow features."""

    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4):
        super().__init__()
        # Use standard deformable attention for flow cross attention
        self.flow_cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout = nn.Dropout(0.1)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, rgb_src, flow_src, pos, reference_points,
                spatial_shapes, level_start_index, key_padding_mask=None):
        """
        Flow cross attention: RGB features as query, flow features as key/value.

        Args:
            rgb_src: RGB features [bs, sum(hi*wi), d_model]
            flow_src: Flow features [bs, sum(hi*wi), d_model]
            pos: Position embeddings for RGB features
            reference_points: Reference points for deformable attention
            spatial_shapes: Spatial shapes of feature levels
            level_start_index: Start index for each level
            key_padding_mask: Key padding mask

        Returns:
            Fused features [bs, sum(hi*wi), d_model]
        """
        # RGB features as query, flow features as key/value
        flow_attn_output = self.flow_cross_attn(
            query=self.with_pos_embed(rgb_src, pos),
            reference_points=reference_points,
            input_flatten=flow_src,  # Flow features as key/value
            spatial_shapes=spatial_shapes,
            level_start_index=level_start_index,
            key_padding_mask=key_padding_mask
        )

        # Add residual connection and normalize
        output = rgb_src + self.dropout(flow_attn_output)
        output = self.norm(output)

        return output

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos


class FlowFusionEncoderLayer(nn.Module):
    """Flow Fusion Encoder Layer with flow cross attention."""

    def __init__(self, d_model=256, d_ffn=1024, dropout=0.1, activation="relu",
                 n_levels=4, n_heads=8, n_points=4, add_channel_attention=False,
                 use_deformable_box_attn=False, box_attn_type='roi_align'):
        super().__init__()

        # Self attention (same as original DINO)
        if use_deformable_box_attn:
            from .deformable_transformer import MSDeformableBoxAttention
            self.self_attn = MSDeformableBoxAttention(d_model, n_levels, n_heads, n_boxes=n_points, used_func=box_attn_type)
        else:
            self.self_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.dropout1 = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)

        # Flow cross attention (NEW)
        self.flow_cross_attn = FlowCrossAttention(d_model, n_levels, n_heads, n_points)

        # FFN (same as original)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = _get_activation_fn(activation, d_model=d_ffn)
        self.dropout2 = nn.Dropout(dropout)
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.dropout3 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)

        # Channel attention (optional, same as original)
        self.add_channel_attention = add_channel_attention
        if add_channel_attention:
            self.activ_channel = _get_activation_fn('dyrelu', d_model=d_model)
            self.norm_channel = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, src):
        """Feed-forward network."""
        src2 = self.linear2(self.dropout2(self.activation(self.linear1(src))))
        src = src + self.dropout3(src2)
        src = self.norm2(src)
        return src

    def forward(self, src, pos, reference_points, spatial_shapes, level_start_index,
                key_padding_mask=None, flow_src=None):
        """
        Forward pass with flow cross attention.

        Args:
            src: RGB features [bs, sum(hi*wi), d_model]
            pos: Position embeddings
            reference_points: Reference points for deformable attention
            spatial_shapes: Spatial shapes of feature levels
            level_start_index: Start index for each level
            key_padding_mask: Key padding mask
            flow_src: Flow features [bs, sum(hi*wi), d_model] (NEW)
        """
        # 1. Self attention (same as original)
        src2 = self.self_attn(self.with_pos_embed(src, pos), reference_points, src,
                             spatial_shapes, level_start_index, key_padding_mask)
        src = src + self.dropout1(src2)
        src = self.norm1(src)

        # 2. Flow cross attention (NEW)
        if flow_src is not None:
            src = self.flow_cross_attn(src, flow_src, pos, reference_points,
                                     spatial_shapes, level_start_index, key_padding_mask)

        # 3. FFN (same as original)
        src = self.forward_ffn(src)

        # 4. Channel attention (optional, same as original)
        if self.add_channel_attention:
            src = self.norm_channel(src + self.activ_channel(src))

        return src


class FlowFusionEncoder(nn.Module):
    """Flow Fusion Encoder with multiple FlowFusionEncoderLayer."""

    def __init__(self, encoder_layer, num_layers, norm=None, d_model=256,
                 num_queries=300, deformable_encoder=False, enc_layer_share=False,
                 two_stage_type='no'):
        super().__init__()

        # Prepare layers
        if num_layers > 0:
            self.layers = _get_clones(encoder_layer, num_layers, layer_share=enc_layer_share)
        else:
            self.layers = []
            del encoder_layer

        self.num_queries = num_queries
        self.deformable_encoder = deformable_encoder
        self.num_layers = num_layers
        self.norm = norm
        self.d_model = d_model
        self.two_stage_type = two_stage_type

    @staticmethod
    def get_reference_points(spatial_shapes, valid_ratios, device):
        """Get reference points for deformable attention."""
        reference_points_list = []
        for lvl, (H_, W_) in enumerate(spatial_shapes):
            ref_y, ref_x = torch.meshgrid(
                torch.linspace(0.5, H_ - 0.5, H_, dtype=torch.float32, device=device),
                torch.linspace(0.5, W_ - 0.5, W_, dtype=torch.float32, device=device)
            )
            ref_y = ref_y.reshape(-1)[None] / (valid_ratios[:, None, lvl, 1] * H_)
            ref_x = ref_x.reshape(-1)[None] / (valid_ratios[:, None, lvl, 0] * W_)
            ref = torch.stack((ref_x, ref_y), -1)
            reference_points_list.append(ref)
        reference_points = torch.cat(reference_points_list, 1)
        reference_points = reference_points[:, :, None] * valid_ratios[:, None]
        return reference_points

    def forward(self, src, pos, spatial_shapes, level_start_index, valid_ratios,
                key_padding_mask=None, flow_src=None, ref_token_index=None,
                ref_token_coord=None):
        """
        Forward pass with flow features.

        Args:
            src: RGB features [bs, sum(hi*wi), d_model]
            pos: Position embeddings
            spatial_shapes: Spatial shapes of feature levels
            level_start_index: Start index for each level
            valid_ratios: Valid ratios for each level
            key_padding_mask: Key padding mask
            flow_src: Flow features [bs, sum(hi*wi), d_model] (NEW)
            ref_token_index: Reference token index
            ref_token_coord: Reference token coordinates
        """
        if self.two_stage_type in ['no', 'standard']:
            assert ref_token_index is None

        output = src

        # Preparation and reshape
        if self.num_layers > 0 and self.deformable_encoder:
            reference_points = self.get_reference_points(spatial_shapes, valid_ratios, device=src.device)

        # Main processing
        for layer_id, layer in enumerate(self.layers):
            if self.deformable_encoder:
                # Pass flow_src to each layer for flow cross attention
                output = layer(src=output, pos=pos, reference_points=reference_points,
                             spatial_shapes=spatial_shapes, level_start_index=level_start_index,
                             key_padding_mask=key_padding_mask, flow_src=flow_src)
            else:
                output = layer(src=output.transpose(0, 1), pos=pos.transpose(0, 1),
                             key_padding_mask=key_padding_mask).transpose(0, 1)

        if self.norm is not None:
            output = self.norm(output)

        return output, None, None  # Keep same return format as original


def _get_clones(module, N, layer_share=False):
    """Helper function to create layer clones."""
    if layer_share:
        return nn.ModuleList([module for i in range(N)])
    else:
        return nn.ModuleList([copy.deepcopy(module) for i in range(N)])