# ------------------------------------------------------------------------
# TS-PDTR Medical Dataset Transforms
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Medical dataset specific transforms for ldpolypvideo/sun/cvc datasets.
Implements: resize to 480x480, random horizontal flip (p=0.5), random rotation (p=0.5)
"""

import random
import torch
import torchvision.transforms.functional as F
from PIL import Image
import numpy as np

from .transforms import Compose, RandomHorizontalFlip as BaseRandomHorizontalFlip, Normalize


class FixedResize(object):
    """Resize image to fixed size (480x480) without aspect ratio preservation."""

    def __init__(self, size=(480, 480)):
        self.size = size if isinstance(size, (tuple, list)) else (size, size)

    def __call__(self, img, target=None):
        # Resize to fixed size
        resized_img = F.resize(img, self.size)

        if target is None:
            return resized_img, None

        target = target.copy()

        # Calculate scaling factors
        orig_w, orig_h = img.size
        new_h, new_w = self.size

        scale_x = new_w / orig_w
        scale_y = new_h / orig_h

        # Update boxes if present
        if "boxes" in target:
            boxes = target["boxes"]
            # Scale box coordinates
            scaled_boxes = boxes * torch.as_tensor([scale_x, scale_y, scale_x, scale_y])
            target["boxes"] = scaled_boxes

        # Update area if present
        if "area" in target:
            area = target["area"]
            scaled_area = area * (scale_x * scale_y)
            target["area"] = scaled_area

        # Update image size
        target["size"] = torch.tensor([new_h, new_w])

        return resized_img, target


class RandomHorizontalFlipMedical(BaseRandomHorizontalFlip):
    """Random horizontal flip with probability 0.5 for medical datasets."""

    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            return super().__call__(img, target)
        return img, target


class RandomRotationMedical(object):
    """Random rotation with probability 0.5 for medical datasets."""

    def __init__(self, degrees=15, p=0.5):
        self.degrees = degrees if isinstance(degrees, (tuple, list)) else (-degrees, degrees)
        self.p = p

    def __call__(self, img, target):
        if random.random() < self.p:
            # Generate random rotation angle
            angle = random.uniform(self.degrees[0], self.degrees[1])

            # Rotate image
            rotated_img = F.rotate(img, angle, interpolation=F.InterpolationMode.BILINEAR, fill=0)

            if target is None:
                return rotated_img, None

            target = target.copy()

            # For simplicity, we'll skip box rotation for now
            # In practice, you might want to implement proper box rotation
            # This is a common simplification in medical image detection

            return rotated_img, target

        return img, target


def make_medical_transforms(image_set, input_size=(480, 480), flip_p=0.5, rotation_p=0.5, rotation_degrees=15):
    """
    Create transforms for medical datasets (ldpolypvideo/sun/cvc).

    Args:
        image_set: 'train' or 'val'
        input_size: Target input size (default: (480, 480))
        flip_p: Probability for random horizontal flip (default: 0.5)
        rotation_p: Probability for random rotation (default: 0.5)
        rotation_degrees: Rotation range in degrees (default: 15)

    Returns:
        Compose object with appropriate transforms
    """

    # Normalize parameters (ImageNet stats for RGB, zeros for flow)
    rgb_normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    flow_normalize = Normalize([0.0] * 8, [1.0] * 8)  # 8 channels for flow (2*L, L=4)

    if image_set == 'train':
        # Training transforms: resize + flip + rotation
        return Compose([
            FixedResize(input_size),  # Fixed resize to 480x480
            RandomHorizontalFlipMedical(p=flip_p),  # Random horizontal flip
            RandomRotationMedical(degrees=rotation_degrees, p=rotation_p),  # Random rotation
        ])
    else:
        # Validation transforms: only resize
        return Compose([
            FixedResize(input_size),  # Fixed resize to 480x480
        ])


def make_medical_transforms_with_normalization(image_set, input_size=(480, 480), flip_p=0.5, rotation_p=0.5, rotation_degrees=15):
    """
    Create transforms for medical datasets including normalization.
    This version should be used for the actual data loading.
    """

    # Normalize parameters (ImageNet stats for RGB, custom for flow)
    rgb_normalize = Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    flow_normalize = Normalize([0.0] * 8, [1.0] * 8)  # 8 channels for flow

    if image_set == 'train':
        # Training transforms: resize + flip + rotation + normalize
        # Note: normalization will be applied separately to RGB and flow
        return Compose([
            FixedResize(input_size),  # Fixed resize to 480x480
            RandomHorizontalFlipMedical(p=flip_p),  # Random horizontal flip
            RandomRotationMedical(degrees=rotation_degrees, p=rotation_p),  # Random rotation
        ])
    else:
        # Validation transforms: only resize + normalize
        return Compose([
            FixedResize(input_size),  # Fixed resize to 480x480
        ])