# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Two-Stream Backbone modules for TS-PDTR.
Supports RGB branch and Flow branch for feature extraction.
"""

from collections import OrderedDict
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models._utils import IntermediateLayerGetter
from typing import Dict, List, Tuple

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from utils.misc import NestedTensor, clean_state_dict, is_main_process
from .position_encoding import build_position_encoding
from .swin_transformer import build_swin_transformer, build_swin_transformer_flow, FlowSwinTransformer
from .detail_aware_conv import DetailAwareConv
from .detail_guided_attention import MultiScaleDetailGuidedAttention, build_reference_pyramid


class FrozenBatchNorm2d(torch.nn.Module):
    """
    BatchNorm2d where the batch statistics and the affine parameters are fixed.
    """

    def __init__(self, n):
        super(FrozenBatchNorm2d, self).__init__()
        self.register_buffer("weight", torch.ones(n))
        self.register_buffer("bias", torch.zeros(n))
        self.register_buffer("running_mean", torch.zeros(n))
        self.register_buffer("running_var", torch.ones(n))

    def _load_from_state_dict(self, state_dict, prefix, local_metadata, strict,
                              missing_keys, unexpected_keys, error_msgs):
        num_batches_tracked_key = prefix + 'num_batches_tracked'
        if num_batches_tracked_key in state_dict:
            del state_dict[num_batches_tracked_key]

        super(FrozenBatchNorm2d, self)._load_from_state_dict(
            state_dict, prefix, local_metadata, strict,
            missing_keys, unexpected_keys, error_msgs)

    def forward(self, x):
        w = self.weight.reshape(1, -1, 1, 1)
        b = self.bias.reshape(1, -1, 1, 1)
        rv = self.running_var.reshape(1, -1, 1, 1)
        rm = self.running_mean.reshape(1, -1, 1, 1)
        eps = 1e-5
        scale = w * (rv + eps).rsqrt()
        bias = b - rm * scale
        return x * scale + bias


class FlowBackboneBase(nn.Module):
    """Flow branch backbone with modified input channels for optical flow."""

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int,
                 return_interm_indices: list, flow_channels: int = 2):
        super().__init__()
        self.flow_channels = flow_channels

        # Modify first layer to accept flow input
        self._modify_first_layer(backbone, flow_channels)

        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)

        return_layers = {}
        for idx, layer_index in enumerate(return_interm_indices):
            return_layers.update({"layer{}".format(5 - len(return_interm_indices) + idx): "{}".format(layer_index)})

        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def _modify_first_layer(self, backbone: nn.Module, flow_channels: int):
        """Modify the first conv layer to accept flow input."""
        # Find the first conv layer
        if hasattr(backbone, 'conv1'):  # ResNet
            original_conv = backbone.conv1
            backbone.conv1 = nn.Conv2d(
                flow_channels,
                original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=original_conv.bias is not None
            )
            # Initialize new weights by averaging RGB weights across input channels
            with torch.no_grad():
                if original_conv.weight.shape[1] == 3:
                    # Average RGB weights for each flow channel
                    avg_weight = original_conv.weight.mean(dim=1, keepdim=True)
                    backbone.conv1.weight[:, :flow_channels] = avg_weight.expand(-1, flow_channels, -1, -1)
        elif hasattr(backbone, 'patch_embed'):  # Swin Transformer
            # Modify patch embedding for flow input
            original_patch_embed = backbone.patch_embed
            # This would need to be adapted based on specific Swin implementation
            pass

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)
        return out


class RGBBackboneBase(nn.Module):
    """RGB branch backbone - same as original DINO backbone."""

    def __init__(self, backbone: nn.Module, train_backbone: bool, num_channels: int, return_interm_indices: list):
        super().__init__()
        for name, parameter in backbone.named_parameters():
            if not train_backbone or 'layer2' not in name and 'layer3' not in name and 'layer4' not in name:
                parameter.requires_grad_(False)

        return_layers = {}
        for idx, layer_index in enumerate(return_interm_indices):
            return_layers.update({"layer{}".format(5 - len(return_interm_indices) + idx): "{}".format(layer_index)})

        self.body = IntermediateLayerGetter(backbone, return_layers=return_layers)
        self.num_channels = num_channels

    def forward(self, tensor_list: NestedTensor):
        xs = self.body(tensor_list.tensors)
        out: Dict[str, NestedTensor] = {}
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]
            out[name] = NestedTensor(x, mask)
        return out


class RGBBackbone(RGBBackboneBase):
    """RGB backbone with DAConv and DGA modules for detail enhancement."""
    def __init__(self, name: str, train_backbone: bool, dilation: bool, return_interm_indices: list,
                 batch_norm=FrozenBatchNorm2d, use_da_conv=False, use_dga=False):
        # Store DAConv and DGA settings first
        self.use_da_conv = use_da_conv
        self.use_dga = use_dga
        self.return_interm_indices = return_interm_indices
        self.backbone_name = name

        if name in ['resnet18', 'resnet34', 'resnet50', 'resnet101']:
            backbone = getattr(torchvision.models, name)(
                replace_stride_with_dilation=[False, False, dilation],
                pretrained=is_main_process(), norm_layer=batch_norm)
            num_channels_all = [256, 512, 1024, 2048]
            num_channels = num_channels_all[4-len(return_interm_indices):]
            self.backbone_type = 'resnet'

        elif name in ['swin_T_224_1k', 'swin_B_224_22k', 'swin_B_384_22k', 'swin_L_224_22k', 'swin_L_384_22k']:
            pretrain_img_size = int(name.split('_')[-2])
            backbone = build_swin_transformer(name, pretrain_img_size=pretrain_img_size,
                                            out_indices=tuple(return_interm_indices),
                                            dilation=dilation)
            # Swin Transformer feature dimensions: [192, 384, 768, 1536] for swin_L
            swin_channels_all = [backbone.num_features[i] for i in range(4)]
            num_channels = [swin_channels_all[i] for i in return_interm_indices]
            self.backbone_type = 'swin'

        else:
            raise NotImplementedError(f"RGB backbone currently doesn't support {name}")

        assert name not in ('resnet18', 'resnet34'), "Only resnet50+ and Swin are available."
        assert return_interm_indices in [[0,1,2,3], [1,2,3], [3]]

        super().__init__(backbone, train_backbone, num_channels, return_interm_indices)

        # Initialize DAConv and DGA modules if enabled
        if self.use_da_conv or self.use_dga:
            self._init_detail_enhancement_modules(num_channels)

    def _init_detail_enhancement_modules(self, num_channels):
        """Initialize DAConv and DGA modules"""
        if self.use_da_conv:
            # DAConv for first level (H/4 * W/4) - applied to first level output
            first_level_channels = num_channels[0]  # First level channels
            self.da_conv = DetailAwareConv(
                in_channels=first_level_channels,
                out_channels=first_level_channels,
                kernel_size=3,
                padding=1,
                reduction_ratio=16
            )

        if self.use_dga:
            # Multi-scale DGA for multiple levels - supports both ResNet and Swin
            self.dga_module = MultiScaleDetailGuidedAttention(
                in_channels_list=num_channels,  # Use actual channel dimensions
                ref_channels=num_channels[0],  # Reference from first level output
                reduction_ratio=16,
                kernel_size=7
            )

    def forward(self, tensor_list: NestedTensor):
        """Forward pass with optional detail enhancement"""
        # Extract base features using original backbone
        if self.backbone_type == 'swin':
            # SwinTransformer returns tuple directly
            features_tuple = self.body(tensor_list)
            xs = {}
            for i, feat in enumerate(features_tuple):
                xs[f"layer{self.return_interm_indices[i] + 1}"] = feat
        else:
            # ResNet uses IntermediateLayerGetter
            xs = self.body(tensor_list.tensors)

        out: Dict[str, NestedTensor] = {}

        # Process each level
        da_conv_output = None
        for name, x in xs.items():
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=x.shape[-2:]).to(torch.bool)[0]

            # Apply DAConv to first level (H/4 * W/4) if enabled
            if self.use_da_conv and name == "layer1":  # First level
                x = self.da_conv(x)
                da_conv_output = x  # Store for DGA reference

            out[name] = NestedTensor(x, mask)

        # Apply DGA to multi-scale features if enabled
        if self.use_dga and da_conv_output is not None:
            # Extract features for DGA processing
            features_list = []
            for idx in self.return_interm_indices:
                layer_name = f"layer{idx + 1}"  # layer1, layer2, layer3, etc.
                if layer_name in out:
                    features_list.append(out[layer_name].tensors)

            # Apply multi-scale DGA
            if len(features_list) > 0:
                enhanced_features = self.dga_module(features_list, da_conv_output)

                # Update output with enhanced features
                for i, idx in enumerate(self.return_interm_indices):
                    layer_name = f"layer{idx + 1}"
                    if layer_name in out and i < len(enhanced_features):
                        enhanced_tensor = enhanced_features[i]
                        original_mask = out[layer_name].mask
                        out[layer_name] = NestedTensor(enhanced_tensor, original_mask)

        return out


class FlowBackbone(FlowBackboneBase):
    """Flow backbone with modified input channels."""
    def __init__(self, name: str, train_backbone: bool, dilation: bool, return_interm_indices: list,
                 flow_channels: int = 2, batch_norm=FrozenBatchNorm2d):
        if name in ['resnet18', 'resnet34', 'resnet50', 'resnet101']:
            backbone = getattr(torchvision.models, name)(
                replace_stride_with_dilation=[False, False, dilation],
                pretrained=is_main_process(), norm_layer=batch_norm)
        else:
            raise NotImplementedError("Why you can get here with name {}".format(name))

        assert name not in ('resnet18', 'resnet34'), "Only resnet50 and resnet101 are available."
        assert return_interm_indices in [[0,1,2,3], [1,2,3], [3]]
        num_channels_all = [256, 512, 1024, 2048]
        num_channels = num_channels_all[4-len(return_interm_indices):]
        super().__init__(backbone, train_backbone, num_channels, return_interm_indices, flow_channels)


class FlowSwinTransformerBackbone(nn.Module):
    """Flow backbone using Swin Transformer with modified input channels."""

    def __init__(self, name: str, train_backbone: bool, dilation: bool, return_interm_indices: list,
                 flow_channels: int = 2):
        super().__init__()
        self.return_interm_indices = return_interm_indices
        self.backbone_name = name

        if name in ['swin_T_224_1k', 'swin_B_224_22k', 'swin_B_384_22k', 'swin_L_224_22k', 'swin_L_384_22k']:
            pretrain_img_size = int(name.split('_')[-2])
            backbone = build_swin_transformer_flow(name, pretrain_img_size=pretrain_img_size,
                                                  out_indices=tuple(return_interm_indices),
                                                  dilation=dilation, flow_channels=flow_channels)
            # Swin Transformer feature dimensions: [192, 384, 768, 1536] for swin_L
            swin_channels_all = [backbone.num_features[i] for i in range(4)]
            self.num_channels = [swin_channels_all[i] for i in return_interm_indices]
            self.backbone_type = 'swin'
        else:
            raise NotImplementedError(f"Flow Swin backbone currently doesn't support {name}")

        assert return_interm_indices in [[0,1,2,3], [1,2,3], [3]]

        # Freeze layers if not training backbone
        if not train_backbone:
            for parameter in backbone.parameters():
                parameter.requires_grad_(False)
        else:
            # For Swin, we typically freeze early stages similar to ResNet
            # Here we freeze all parameters for consistency with ResNet approach
            for name, parameter in backbone.named_parameters():
                parameter.requires_grad_(False)  # Freeze all by default for now

        self.body = backbone

    def forward(self, tensor_list: NestedTensor):
        """Forward pass for flow Swin Transformer backbone"""
        # SwinTransformer returns tuple directly
        features_tuple = self.body(tensor_list)
        out: Dict[str, NestedTensor] = {}

        for i, feat in enumerate(features_tuple):
            m = tensor_list.mask
            assert m is not None
            mask = F.interpolate(m[None].float(), size=feat.shape[-2:]).to(torch.bool)[0]
            layer_name = f"layer{self.return_interm_indices[i] + 1}"
            out[layer_name] = NestedTensor(feat, mask)

        return out


class TwoStreamBackbone(nn.Module):
    """Two-stream backbone combining RGB and Flow branches."""

    def __init__(self, rgb_backbone: nn.Module, flow_backbone: nn.Module):
        super().__init__()
        self.rgb_backbone = rgb_backbone
        self.flow_backbone = flow_backbone
        self.num_channels = rgb_backbone.num_channels  # Assume same channel dims for both streams

    def forward(self, rgb_tensor: NestedTensor, flow_tensor: NestedTensor):
        """
        Forward pass for both RGB and Flow streams.

        Args:
            rgb_tensor: RGB image input (H, W, 3)
            flow_tensor: Optical flow input (H, W, 2*L) - already stacked and normalized

        Returns:
            rgb_features: Multi-scale RGB features
            flow_features: Multi-scale flow features
        """
        rgb_features = self.rgb_backbone(rgb_tensor)
        flow_features = self.flow_backbone(flow_tensor)

        return rgb_features, flow_features


class TwoStreamJoiner(nn.Module):
    """Joiner for two-stream backbone with separate position embeddings."""

    def __init__(self, two_stream_backbone, rgb_position_embedding, flow_position_embedding):
        super().__init__()
        self.backbone = two_stream_backbone
        self.rgb_position_embedding = rgb_position_embedding
        self.flow_position_embedding = flow_position_embedding

    def forward(self, rgb_tensor: NestedTensor, flow_tensor: NestedTensor):
        # Extract features from both streams
        rgb_features, flow_features = self.backbone(rgb_tensor, flow_tensor)

        # Prepare output lists with position embeddings
        rgb_out = []
        rgb_pos = []
        flow_out = []
        flow_pos = []

        # Process RGB features
        for name, x in rgb_features.items():
            rgb_out.append(x)
            rgb_pos.append(self.rgb_position_embedding(x).to(x.tensors.dtype))

        # Process Flow features
        for name, x in flow_features.items():
            flow_out.append(x)
            flow_pos.append(self.flow_position_embedding(x).to(x.tensors.dtype))

        return rgb_out, rgb_pos, flow_out, flow_pos


def build_two_stream_backbone(args):
    """
    Build two-stream backbone with RGB and Flow branches.

    Useful args:
        - backbone: backbone name
        - lr_backbone: learning rate for backbone
        - dilation
        - return_interm_indices: available: [0,1,2,3], [1,2,3], [3]
        - flow_channels: number of flow input channels (2*L, default: 2)
        - use_da_conv: whether to use Detail-Aware Convolution
        - use_dga: whether to use Detail-Guided Attention
    """
    rgb_position_embedding = build_position_encoding(args)
    flow_position_embedding = build_position_embedding(args)

    train_backbone = args.lr_backbone > 0
    if not train_backbone:
        raise ValueError("Please set lr_backbone > 0")

    return_interm_indices = args.return_interm_indices
    assert return_interm_indices in [[0,1,2,3], [1,2,3], [3]]

    # Get flow channels (2*L, where L is number of stacked flow frames)
    flow_channels = getattr(args, 'flow_channels', 2)

    # Get detail enhancement settings
    use_da_conv = getattr(args, 'use_da_conv', False)
    use_dga = getattr(args, 'use_dga', False)

    # Build RGB backbone with detail enhancement
    if args.backbone in ['resnet50', 'resnet101']:
        rgb_backbone = RGBBackbone(args.backbone, train_backbone, args.dilation,
                                  return_interm_indices, FrozenBatchNorm2d,
                                  use_da_conv=use_da_conv, use_dga=use_dga)
        flow_backbone = FlowBackbone(args.backbone, train_backbone, args.dilation,
                                   return_interm_indices, flow_channels, FrozenBatchNorm2d)
        bb_num_channels = rgb_backbone.num_channels

        if use_da_conv or use_dga:
            print(f"RGB backbone enhanced with: {'DAConv' if use_da_conv else ''} {'+ DGA' if use_dga else ''}")

    elif args.backbone in ['swin_T_224_1k', 'swin_B_224_22k', 'swin_B_384_22k', 'swin_L_224_22k', 'swin_L_384_22k']:
        rgb_backbone = RGBBackbone(args.backbone, train_backbone, args.dilation,
                                  return_interm_indices, FrozenBatchNorm2d,
                                  use_da_conv=use_da_conv, use_dga=use_dga)

        # Build flow backbone with Swin Transformer
        flow_backbone = FlowSwinTransformerBackbone(args.backbone, train_backbone, args.dilation,
                                                   return_interm_indices, flow_channels)

        bb_num_channels = rgb_backbone.num_channels

        if use_da_conv or use_dga:
            print(f"Swin-L RGB backbone enhanced with: {'DAConv' if use_da_conv else ''} {'+ DGA' if use_dga else ''}")

    else:
        raise NotImplementedError(f"Two-stream backbone currently doesn't support {args.backbone}")

    # Create two-stream backbone
    two_stream_backbone = TwoStreamBackbone(rgb_backbone, flow_backbone)

    # Create joiner
    model = TwoStreamJoiner(two_stream_backbone, rgb_position_embedding, flow_position_embedding)
    model.num_channels = bb_num_channels

    assert isinstance(bb_num_channels, List), "bb_num_channels is expected to be a List but {}".format(type(bb_num_channels))
    return model