# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

"""
TS-PDTR: Revisiting Challenges in Real-world Video Colonoscopy using End-to-End Two Stream Polyp Detection Transformer (TS-PDTR).
"""

import copy
import math
from typing import List
import torch
import torch.nn.functional as F
from torch import nn
from torchvision.ops.boxes import nms

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils import box_ops
from utils.misc import (NestedTensor, nested_tensor_from_tensor_list,
                       accuracy, get_world_size, interpolate,
                       is_dist_avail_and_initialized, inverse_sigmoid)

from .two_stream_backbone import build_two_stream_backbone
from .flow_fusion_encoder import FlowFusionEncoder, FlowFusionEncoderLayer
from .deformable_transformer import build_deformable_transformer
from .matcher import build_matcher
from .utils import sigmoid_focal_loss, MLP
from .dn_components import prepare_for_cdn, dn_post_process


class TS_PDTR(nn.Module):
    """TS-PDTR: Two-Stream Progressive Detection Transformer."""

    def __init__(self, two_stream_backbone, transformer, num_classes, num_queries,
                 aux_loss=False, iter_update=False,
                 query_dim=2,
                 random_refpoints_xy=False,
                 fix_refpoints_hw=-1,
                 num_feature_levels=1,
                 nheads=8,
                 # two stage
                 two_stage_type='no',
                 two_stage_add_query_num=0,
                 dec_pred_class_embed_share=True,
                 dec_pred_bbox_embed_share=True,
                 two_stage_class_embed_share=True,
                 two_stage_bbox_embed_share=True,
                 decoder_sa_type='sa',
                 num_patterns=0,
                 dn_number=100,
                 dn_box_noise_scale=0.4,
                 dn_label_noise_ratio=0.5,
                 dn_labelbook_size=100,
                 # flow fusion specific
                 flow_fusion_encoder=True,
                 flow_channels=2,
                 flow_loss_coef=1.0,
                 ):
        super().__init__()
        self.num_queries = num_queries
        self.transformer = transformer
        self.num_classes = num_classes
        self.hidden_dim = hidden_dim = transformer.d_model
        self.num_feature_levels = num_feature_levels
        self.nheads = nheads
        self.label_enc = nn.Embedding(dn_labelbook_size + 1, hidden_dim)

        # Two-stream backbone
        self.two_stream_backbone = two_stream_backbone
        self.flow_fusion_encoder = flow_fusion_encoder
        self.flow_channels = flow_channels
        self.flow_loss_coef = flow_loss_coef

        # setting query dim
        self.query_dim = query_dim
        assert query_dim == 4
        self.random_refpoints_xy = random_refpoints_xy
        self.fix_refpoints_hw = fix_refpoints_hw

        # for dn training
        self.num_patterns = num_patterns
        self.dn_number = dn_number
        self.dn_box_noise_scale = dn_box_noise_scale
        self.dn_label_noise_ratio = dn_label_noise_ratio
        self.dn_labelbook_size = dn_labelbook_size

        # prepare input projection layers for RGB and flow
        if num_feature_levels > 1:
            num_backbone_outs = len(two_stream_backbone.num_channels)
            input_proj_list = []
            for _ in range(num_backbone_outs):
                in_channels = two_stream_backbone.num_channels[_]
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
            for _ in range(num_feature_levels - num_backbone_outs):
                input_proj_list.append(nn.Sequential(
                    nn.Conv2d(in_channels, hidden_dim, kernel_size=3, stride=2, padding=1),
                    nn.GroupNorm(32, hidden_dim),
                ))
                in_channels = hidden_dim
            self.input_proj = nn.ModuleList(input_proj_list)
        else:
            self.input_proj = nn.ModuleList([
                nn.Sequential(
                    nn.Conv2d(two_stream_backbone.num_channels[0], hidden_dim, kernel_size=1),
                    nn.GroupNorm(32, hidden_dim),
                )])

        self.aux_loss = aux_loss
        self.iter_update = iter_update

        # prepare pred layers
        self.dec_pred_class_embed_share = dec_pred_class_embed_share
        self.dec_pred_bbox_embed_share = dec_pred_bbox_embed_share

        # prepare class & box embed
        _class_embed = nn.Linear(hidden_dim, num_classes)
        _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        nn.init.constant_(_bbox_embed.layers[-1].weight.data, 0)
        nn.init.constant_(_bbox_embed.layers[-1].bias.data, 0)

        if dec_pred_bbox_embed_share:
            box_embed_layerlist = [_bbox_embed for i in range(transformer.num_decoder_layers)]
        else:
            box_embed_layerlist = [copy.deepcopy(_bbox_embed) for i in range(transformer.num_decoder_layers)]
        if dec_pred_class_embed_share:
            class_embed_layerlist = [_class_embed for i in range(transformer.num_decoder_layers)]
        else:
            class_embed_layerlist = [copy.deepcopy(_class_embed) for i in range(transformer.num_decoder_layers)]

        self.transformer.decoder.bbox_embed = box_embed_layerlist
        self.transformer.decoder.class_embed = class_embed_layerlist

        # two stage
        self.two_stage_type = two_stage_type
        self.two_stage_add_query_num = two_stage_add_query_num
        assert two_stage_type in ['no', 'standard'], "unknown param {} of two_stage_type".format(two_stage_type)
        if two_stage_type != 'no':
            if two_stage_bbox_embed_share:
                assert dec_pred_class_embed_share and dec_pred_bbox_embed_share
                self.transformer.enc_out_bbox_embed = _bbox_embed
            else:
                self.transformer.enc_out_bbox_embed = copy.deepcopy(_bbox_embed)

            if two_stage_class_embed_share:
                assert dec_pred_class_embed_share and dec_pred_bbox_embed_share
                self.transformer.enc_out_class_embed = _class_embed
            else:
                self.transformer.enc_out_class_embed = copy.deepcopy(_class_embed)

            self.refpoint_embed = None
            if self.two_stage_add_query_num > 0:
                self.init_ref_points(two_stage_add_query_num)

        self.decoder_sa_type = decoder_sa_type
        assert decoder_sa_type in ['sa', 'ca_label', 'ca_content']

        # prepare denoising training
        self.dn_number = dn_number
        self.label_enc = nn.Embedding(dn_labelbook_size + 1, hidden_dim)

    def init_ref_points(self, use_num_queries):
        self.refpoint_embed = nn.Embedding(use_num_queries, 4)

        if self.random_refpoints_xy:
            self.refpoint_embed.weight.data[:, :2].uniform_(0, 1)
            self.refpoint_embed.weight.data[:, :2] = inverse_sigmoid(self.refpoint_embed.weight.data[:, :2])
            self.refpoint_embed.weight.data[:, :2].requires_grad = False

    def forward(self, rgb_images: NestedTensor, flow_images: NestedTensor, targets: List = None):
        """
        Forward pass for TS-PDTR.

        Args:
            rgb_images: RGB images (NestedTensor)
            flow_images: Flow images (NestedTensor)
            targets: Target annotations
        """
        # Extract features using two-stream backbone
        rgb_features, rgb_pos_embeds, flow_features, flow_pos_embeds = self.two_stream_backbone(rgb_images, flow_images)

        # Project features to hidden dimension
        rgb_srcs = []
        flow_srcs = []
        masks = []
        pos_embeds = []

        for lvl, (rgb_feat, flow_feat, rgb_pos, flow_pos) in enumerate(zip(rgb_features, flow_features, rgb_pos_embeds, flow_pos_embeds)):
            rgb_src, mask = rgb_feat.decompose()
            flow_src, _ = flow_feat.decompose()

            # Project RGB features
            if lvl < len(self.input_proj):
                rgb_src_proj = self.input_proj[lvl](rgb_src)
                flow_src_proj = self.input_proj[lvl](flow_src)
            else:
                # Use the last projection layer for additional levels
                rgb_src_proj = self.input_proj[-1](rgb_src)
                flow_src_proj = self.input_proj[-1](flow_src)

            rgb_srcs.append(rgb_src_proj)
            flow_srcs.append(flow_src_proj)
            masks.append(mask)
            pos_embeds.append(rgb_pos)  # Use RGB position embeddings as main ones

        # Handle multi-scale features
        if self.num_feature_levels > len(rgb_srcs):
            src_proj = self.input_proj[len(rgb_srcs)]
            for lvl in range(len(rgb_srcs), self.num_feature_levels):
                if lvl == len(rgb_srcs):
                    # Use stride 2 conv on the last level
                    rgb_src = src_proj(rgb_features[-1].tensors)
                    flow_src = src_proj(flow_features[-1].tensors)
                else:
                    # Use stride 2 conv on previous level
                    rgb_src = src_proj(rgb_srcs[-1])
                    flow_src = src_proj(flow_srcs[-1])

                rgb_srcs.append(rgb_src)
                flow_srcs.append(flow_src)
                masks.append(F.interpolate(masks[-1], size=rgb_src.shape[-2:], mode='nearest'))
                pos_embeds.append(F.interpolate(pos_embeds[-1], size=rgb_src.shape[-2:], mode='nearest'))

        # Prepare input for transformer
        query_embeds = None
        if not self.two_stage_type != 'no' or self.two_stage_add_query_num == 0:
            query_embeds = self.transformer.tgt_embed.weight

        # Denoising training preparation
        if self.dn_number > 0 and targets is not None:
            input_query_label, input_query_bbox, attn_mask, dn_meta = prepare_for_cdn(
                targets, self.dn_number, self.num_queries, self.num_classes,
                self.hidden_dim, self.label_enc, self.dn_box_noise_scale,
                self.dn_label_noise_ratio, self.training, self.num_patterns,
                self.dn_labelbook_size
            )
        else:
            input_query_bbox = input_query_label = attn_mask = dn_meta = None

        # Forward through transformer with flow fusion
        hs, reference, hs_enc, ref_enc, init_box_proposal = self.transformer(
            rgb_srcs, masks, query_embeds, pos_embeds, input_query_label,
            input_query_bbox, attn_mask, flow_srcs=flow_srcs
        )

        # Decode outputs
        outputs_class = []
        outputs_coord = []
        for lvl in range(hs.shape[0]):
            if lvl == 0:
                reference_before_sigmoid = inverse_sigmoid(reference)
                outputs_class.append(self.transformer.decoder.class_embed[lvl](hs[lvl]))
                tmp = self.transformer.decoder.bbox_embed[lvl](hs[lvl])
                if reference.shape[-1] == 4:
                    tmp += reference_before_sigmoid
                outputs_coord.append(tmp.sigmoid())
            else:
                outputs_class.append(self.transformer.decoder.class_embed[lvl](hs[lvl]))
                tmp = self.transformer.decoder.bbox_embed[lvl](hs[lvl])
                tmp += inverse_sigmoid(reference)
                outputs_coord.append(tmp.sigmoid())

        outputs_class = torch.stack(outputs_class)
        outputs_coord = torch.stack(outputs_coord)

        # Prepare output
        out = {'pred_logits': outputs_class[-1], 'pred_boxes': outputs_coord[-1]}

        if self.aux_loss:
            out['aux_outputs'] = self._set_aux_loss(outputs_class, outputs_coord)

        # Encoder output for two-stage
        if hs_enc is not None:
            if self.training:
                out['enc_outputs'] = {'pred_logits': self.transformer.enc_out_class_embed(hs_enc[-1]),
                                     'pred_boxes': self.transformer.enc_out_bbox_embed(hs_enc[-1])}

        # Denoising output
        if self.dn_number > 0 and dn_meta is not None:
            out['dn_meta'] = dn_meta

        return out

    @torch.jit.unused
    def _set_aux_loss(self, outputs_class, outputs_coord):
        return [{'pred_logits': a, 'pred_boxes': b}
                for a, b in zip(outputs_class[:-1], outputs_coord[:-1])]


def build_ts_pdtr(args):
    """Build TS-PDTR model."""
    # Build two-stream backbone
    two_stream_backbone = build_two_stream_backbone(args)

    # Build transformer with flow fusion encoder
    transformer = build_deformable_transformer(args)

    # Replace encoder with flow fusion encoder if specified
    if getattr(args, 'flow_fusion_encoder', False):
        # Create flow fusion encoder layer
        flow_encoder_layer = FlowFusionEncoderLayer(
            d_model=args.hidden_dim,
            d_ffn=args.dim_feedforward,
            dropout=args.dropout,
            activation=args.transformer_activation,
            n_levels=args.num_feature_levels,
            n_heads=args.nheads,
            n_points=args.enc_n_points,
            add_channel_attention=False,  # You can add this if needed
            use_deformable_box_attn=False,
            box_attn_type=args.box_attn_type,
        )

        # Create flow fusion encoder
        flow_encoder = FlowFusionEncoder(
            encoder_layer=flow_encoder_layer,
            num_layers=args.enc_layers,
            norm=nn.LayerNorm(args.hidden_dim) if args.pre_norm else None,
            d_model=args.hidden_dim,
            num_queries=args.num_queries,
            deformable_encoder=True,
            enc_layer_share=False,
            two_stage_type=args.two_stage_type,
        )

        # Replace the encoder in transformer
        transformer.encoder = flow_encoder

    model = TS_PDTR(
        two_stream_backbone=two_stream_backbone,
        transformer=transformer,
        num_classes=args.num_classes,
        num_queries=args.num_queries,
        aux_loss=True,
        iter_update=True,
        query_dim=4,
        random_refpoints_xy=args.random_refpoints_xy,
        fix_refpoints_hw=args.fix_refpoints_hw,
        num_feature_levels=args.num_feature_levels,
        nheads=args.nheads,
        two_stage_type=args.two_stage_type,
        two_stage_add_query_num=args.two_stage_add_query_num,
        dec_pred_class_embed_share=args.dec_pred_class_embed_share,
        dec_pred_bbox_embed_share=args.dec_pred_bbox_embed_share,
        two_stage_class_embed_share=args.two_stage_class_embed_share,
        two_stage_bbox_embed_share=args.two_stage_bbox_embed_share,
        decoder_sa_type=args.decoder_sa_type,
        num_patterns=args.num_patterns,
        dn_number=args.dn_number,
        dn_box_noise_scale=args.dn_box_noise_scale,
        dn_label_noise_ratio=args.dn_label_noise_ratio,
        dn_labelbook_size=args.dn_labelbook_size,
        # Flow fusion specific
        flow_fusion_encoder=getattr(args, 'flow_fusion_encoder', True),
        flow_channels=getattr(args, 'flow_channels', 2),
        flow_loss_coef=getattr(args, 'flow_loss_coef', 1.0),
    )

    return model