# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Detail-Aware Convolution (DAConv) module for medical image feature enhancement.
Implements 5 parallel convolutions: VC, CDC, ADC, HDC, VDC with adaptive weighting.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class CentralDifferenceConv(nn.Module):
    """Central Difference Convolution (CDC)"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)

    def forward(self, x):
        # CDC kernel: center weight = 0, neighbors = 1
        B, C, H, W = x.shape
        device = x.device

        # Create CDC kernel weights
        kernel_size = self.conv.kernel_size[0]
        cdc_kernel = torch.ones_like(self.conv.weight)

        # Set center to 0 for difference calculation
        center_idx = kernel_size // 2
        cdc_kernel[:, :, center_idx, center_idx] = 0

        # Apply CDC: convolve with difference kernel
        return F.conv2d(x, cdc_kernel, self.conv.bias, self.conv.stride,
                       self.conv.padding, self.conv.dilation, self.conv.groups)


class AngularDifferenceConv(nn.Module):
    """Angular Difference Convolution (ADC)"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)

    def forward(self, x):
        # ADC: angular differences (diagonal neighbors)
        B, C, H, W = x.shape

        # Create ADC kernel emphasizing diagonal differences
        kernel_size = self.conv.kernel_size[0]
        adc_kernel = torch.zeros_like(self.conv.weight)

        # Set diagonal elements to 1, center to 0
        center_idx = kernel_size // 2
        for i in range(kernel_size):
            for j in range(kernel_size):
                if abs(i - center_idx) == abs(j - center_idx) and (i != center_idx or j != center_idx):
                    adc_kernel[:, :, i, j] = 1

        return F.conv2d(x, adc_kernel, self.conv.bias, self.conv.stride,
                       self.conv.padding, self.conv.dilation, self.conv.groups)


class HorizontalDifferenceConv(nn.Module):
    """Horizontal Difference Convolution (HDC)"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)

    def forward(self, x):
        # HDC: horizontal gradient (Sobel-like)
        B, C, H, W = x.shape

        # Create HDC kernel (horizontal gradient)
        kernel_size = self.conv.kernel_size[0]
        hdc_kernel = torch.zeros_like(self.conv.weight)

        # Horizontal gradient kernel (similar to Sobel/Prewitt)
        center_idx = kernel_size // 2
        for i in range(kernel_size):
            for j in range(kernel_size):
                if j < center_idx:
                    hdc_kernel[:, :, i, j] = -1
                elif j > center_idx:
                    hdc_kernel[:, :, i, j] = 1
                # center remains 0

        return F.conv2d(x, hdc_kernel, self.conv.bias, self.conv.stride,
                       self.conv.padding, self.conv.dilation, self.conv.groups)


class VerticalDifferenceConv(nn.Module):
    """Vertical Difference Convolution (VDC)"""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, dilation=1, groups=1, bias=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups, bias)

    def forward(self, x):
        # VDC: vertical gradient (Sobel-like)
        B, C, H, W = x.shape

        # Create VDC kernel (vertical gradient)
        kernel_size = self.conv.kernel_size[0]
        vdc_kernel = torch.zeros_like(self.conv.weight)

        # Vertical gradient kernel (similar to Sobel/Prewitt)
        center_idx = kernel_size // 2
        for i in range(kernel_size):
            for j in range(kernel_size):
                if i < center_idx:
                    vdc_kernel[:, :, i, j] = -1
                elif i > center_idx:
                    vdc_kernel[:, :, i, j] = 1
                # center remains 0

        return F.conv2d(x, vdc_kernel, self.conv.bias, self.conv.stride,
                       self.conv.padding, self.conv.dilation, self.conv.groups)


class DetailAwareConv(nn.Module):
    """
    Detail-Aware Convolution (DAConv) module.
    Combines 5 parallel convolutions: VC, CDC, ADC, HDC, VDC with adaptive weighting.
    """

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 dilation=1, groups=1, bias=True, reduction_ratio=16):
        super().__init__()

        # 5 parallel convolution branches
        self.vanilla_conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding,
                                     dilation, groups, bias)
        self.cdc_conv = CentralDifferenceConv(in_channels, out_channels, kernel_size, stride, padding,
                                              dilation, groups, bias)
        self.adc_conv = AngularDifferenceConv(in_channels, out_channels, kernel_size, stride, padding,
                                              dilation, groups, bias)
        self.hdc_conv = HorizontalDifferenceConv(in_channels, out_channels, kernel_size, stride, padding,
                                                 dilation, groups, bias)
        self.vdc_conv = VerticalDifferenceConv(in_channels, out_channels, kernel_size, stride, padding,
                                              dilation, groups, bias)

        # Adaptive weight generation
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, in_channels // reduction_ratio, 1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(in_channels // reduction_ratio, 5, 1, bias=False)  # 5 branches
        self.softmax = nn.Softmax(dim=1)

    def forward(self, x):
        batch_size = x.size(0)

        # Generate adaptive weights for each branch
        weights = self.max_pool(x)  # [B, C, 1, 1]
        weights = self.fc1(weights)  # [B, C//r, 1, 1]
        weights = self.relu(weights)
        weights = self.fc2(weights)  # [B, 5, 1, 1]
        weights = self.softmax(weights)  # [B, 5, 1, 1] - softmax over channel dimension

        # Apply each convolution branch
        vanilla_out = self.vanilla_conv(x)      # [B, out_channels, H, W]
        cdc_out = self.cdc_conv(x)              # [B, out_channels, H, W]
        adc_out = self.adc_conv(x)              # [B, out_channels, H, W]
        hdc_out = self.hdc_conv(x)              # [B, out_channels, H, W]
        vdc_out = self.vdc_conv(x)              # [B, out_channels, H, W]

        # Weighted combination
        # weights: [B, 5, 1, 1]
        # Split weights for each branch
        w_vanilla = weights[:, 0:1, :, :]  # [B, 1, 1, 1]
        w_cdc = weights[:, 1:2, :, :]      # [B, 1, 1, 1]
        w_adc = weights[:, 2:3, :, :]      # [B, 1, 1, 1]
        w_hdc = weights[:, 3:4, :, :]      # [B, 1, 1, 1]
        w_vdc = weights[:, 4:5, :, :]      # [B, 1, 1, 1]

        # Apply weights and sum
        output = (w_vanilla * vanilla_out + w_cdc * cdc_out + w_adc * adc_out +
                 w_hdc * hdc_out + w_vdc * vdc_out)  # [B, out_channels, H, W]

        return output


# Alias for easier usage
DAConv = DetailAwareConv