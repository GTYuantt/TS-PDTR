# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Detail-Guided Attention (DGA) module for channel-specific spatial attention.
Uses high-resolution reference features to guide attention map generation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ChannelAttention(nn.Module):
    """Channel attention module"""

    def __init__(self, in_channels, reduction_ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_channels // reduction_ratio, in_channels, 1, bias=False)

    def forward(self, x):
        # Global average pooling over spatial dimensions
        y = self.avg_pool(x)  # [B, C, 1, 1]
        y = self.fc1(y)       # [B, C//r, 1, 1]
        y = self.relu(y)
        y = self.fc2(y)       # [B, C, 1, 1]
        return y  # Channel attention weights [B, C, 1, 1]


class SpatialAttention(nn.Module):
    """Spatial attention module"""

    def __init__(self, in_channels, kernel_size=7):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)  # GAP over spatial
        self.max_pool = nn.AdaptiveMaxPool2d(1)  # GMP over spatial
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size//2, bias=False)

    def forward(self, x):
        # Global average pooling over channels
        avg_out = torch.mean(x, dim=1, keepdim=True)  # [B, 1, H, W]
        # Global max pooling over channels
        max_out, _ = torch.max(x, dim=1, keepdim=True)  # [B, 1, H, W]
        # Concatenate and convolve
        y = torch.cat([avg_out, max_out], dim=1)  # [B, 2, H, W]
        y = self.conv(y)  # [B, 1, H, W]
        return y  # Spatial attention map [B, 1, H, W]


class DetailGuidedAttention(nn.Module):
    """
    Detail-Guided Attention (DGA) module.
    Generates channel-specific Spatial Attention Maps (SAMs) using high-resolution reference features.
    """

    def __init__(self, in_channels, ref_channels, reduction_ratio=16, kernel_size=7, num_groups=None):
        super().__init__()

        # Channel attention
        self.channel_att = ChannelAttention(in_channels, reduction_ratio)

        # Spatial attention
        self.spatial_att = SpatialAttention(in_channels, kernel_size)

        # Reference feature processing
        self.ref_conv = nn.Conv2d(ref_channels, in_channels, 1, bias=False)  # Match channels
        self.ref_downsample = nn.AdaptiveMaxPool2d(1)  # Local max pooling for downsampling

        # Final refinement layers
        if num_groups is None:
            num_groups = in_channels  # Group number equals C by default

        self.channel_shuffle = ChannelShuffle(2 * in_channels)  # For concatenated features
        self.final_conv = nn.Conv2d(2 * in_channels, in_channels, kernel_size,
                                   padding=kernel_size//2, groups=num_groups, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x, ref_features):
        """
        Forward pass of DGA module.

        Args:
            x: Input features [B, C, H, W]
            ref_features: High-resolution reference features from DAConv [B, C_ref, H_ref, W_ref]

        Returns:
            Enhanced features [B, C, H, W]
        """
        B, C, H, W = x.shape

        # Step 1: Calculate channel attention Wc and spatial attention Ws
        Wc = self.channel_att(x)  # [B, C, 1, 1]
        Ws = self.spatial_att(x)  # [B, 1, H, W]

        # Step 2: Calculate coarse channel-specific SAMs Wcoa
        # Broadcast Wc to match spatial dimensions
        Wc_broadcast = Wc.expand(-1, -1, H, W)  # [B, C, H, W]
        # Broadcast Ws to match channel dimensions
        Ws_broadcast = Ws.expand(-1, C, -1, -1)  # [B, C, H, W]

        Wcoa = Wc_broadcast + Ws_broadcast  # [B, C, H, W]

        # Step 3: Calculate refined channel-specific SAMs W
        # Process reference features
        ref_processed = self.ref_conv(ref_features)  # [B, C, H_ref, W_ref]
        ref_downsampled = self.ref_downsample(ref_processed)  # [B, C, 1, 1]
        # Upsample to match Wcoa size
        ref_upsampled = F.interpolate(ref_downsampled, size=(H, W), mode='nearest')  # [B, C, H, W]

        # Concatenate Wcoa and reference features
        concatenated = torch.cat([ref_upsampled, Wcoa], dim=1)  # [B, 2*C, H, W]

        # Apply channel shuffle and group convolution
        shuffled = self.channel_shuffle(concatenated)  # [B, 2*C, H, W]
        refined = self.final_conv(shuffled)  # [B, C, H, W]
        W = self.sigmoid(refined)  # [B, C, H, W]

        # Apply attention to input features
        x_enhanced = x * W  # [B, C, H, W]

        # Add skip connection
        output = x_enhanced + x  # [B, C, H, W]

        return output


class ChannelShuffle(nn.Module):
    """Channel shuffle operation for efficient convolutions"""

    def __init__(self, groups):
        super().__init__()
        self.groups = groups

    def forward(self, x):
        batch_size, channels, height, width = x.size()
        channels_per_group = channels // self.groups

        # Reshape for channel shuffle
        x = x.view(batch_size, self.groups, channels_per_group, height, width)
        x = x.transpose(1, 2).contiguous()
        x = x.view(batch_size, channels, height, width)

        return x


class LocalMaxPool(nn.Module):
    """Local max pooling for downsampling reference features"""

    def __init__(self, kernel_size=3, stride=2, padding=1):
        super().__init__()
        self.pool = nn.MaxPool2d(kernel_size, stride, padding)

    def forward(self, x):
        return self.pool(x)


def build_reference_pyramid(ref_features, target_sizes):
    """
    Build reference feature pyramid by downsampling high-resolution reference features.

    Args:
        ref_features: High-resolution reference features [B, C, H, W]
        target_sizes: List of target sizes [(H1, W1), (H2, W2), ...]

    Returns:
        List of reference features at different scales
    """
    ref_pyramid = []
    current_ref = ref_features

    for target_size in target_sizes:
        # Downsample to target size
        downsampled = F.interpolate(current_ref, size=target_size, mode='bilinear', align_corners=False)
        ref_pyramid.append(downsampled)

    return ref_pyramid


class MultiScaleDetailGuidedAttention(nn.Module):
    """
    Multi-scale Detail-Guided Attention module.
    Applies DGA to multiple scale features using a shared reference feature pyramid.
    """

    def __init__(self, in_channels_list, ref_channels, reduction_ratio=16, kernel_size=7):
        super().__init__()

        # Create DGA modules for each scale
        self.dga_modules = nn.ModuleList([
            DetailGuidedAttention(in_channels, ref_channels, reduction_ratio, kernel_size)
            for in_channels in in_channels_list
        ])

    def forward(self, features_list, ref_features):
        """
        Apply DGA to multiple scale features.

        Args:
            features_list: List of features at different scales
            ref_features: Reference features from DAConv

        Returns:
            List of enhanced features
        """
        enhanced_features = []

        # Build reference pyramid
        target_sizes = [(feat.shape[2], feat.shape[3]) for feat in features_list]
        ref_pyramid = build_reference_pyramid(ref_features, target_sizes)

        # Apply DGA to each scale
        for i, (features, dga_module) in enumerate(zip(features_list, self.dga_modules)):
            enhanced = dga_module(features, ref_pyramid[i])
            enhanced_features.append(enhanced)

        return enhanced_features


# Alias for easier usage
DGA = DetailGuidedAttention
MultiScaleDGA = MultiScaleDetailGuidedAttention