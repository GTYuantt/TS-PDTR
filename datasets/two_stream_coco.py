# ------------------------------------------------------------------------
# TS-PDTR
# Copyright (c) 2024. All Rights Reserved.
# ------------------------------------------------------------------------

"""
Two-stream COCO dataset that supports both RGB and optical flow inputs.
"""

import os
import json
from pathlib import Path
import torch
import torchvision
from torchvision.datasets import CocoDetection
from PIL import Image
import numpy as np
from typing import Any, Callable, Optional, Tuple, Dict

from .coco import get_aux_target_hacks_list, make_coco_transforms
from .medical_transforms import make_medical_transforms


def read_flo_file(filename):
    """
    Read optical flow file in .flo format.
    Returns (H, W, 2) numpy array.
    """
    with open(filename, 'rb') as f:
        magic = np.fromfile(f, np.float32, count=1)
        if magic != 202021.25:
            raise ValueError('Magic number incorrect. Invalid .flo file')

        w = np.fromfile(f, np.int32, count=1)[0]
        h = np.fromfile(f, np.int32, count=1)[0]

        data = np.fromfile(f, np.float32, count=2 * w * h)
        data = np.resize(data, (h, w, 2))

    return data


class TwoStreamCocoDetection(CocoDetection):
    """COCO dataset with both RGB and optical flow inputs."""

    def __init__(self, rgb_root: str, flow_root: str, ann_file: str,
                 flow_stack_length: int = 4, transforms: Optional[Callable] = None,
                 return_masks: bool = False, aux_target_hacks: Optional[Callable] = None):
        """
        Args:
            rgb_root: Path to RGB images
            flow_root: Path to optical flow images (same directory as RGB)
            ann_file: Path to annotation file
            flow_stack_length: Number of flow frames to stack (L)
            transforms: Transform function
            return_masks: Whether to return masks
            aux_target_hacks: Auxiliary target processing functions
        """
        super().__init__(rgb_root, ann_file, transform=None, target_transform=None)

        self.rgb_root = rgb_root
        self.flow_root = flow_root
        self.flow_stack_length = flow_stack_length
        self.flow_channels = 2 * flow_stack_length  # 2 channels per flow frame
        self.transforms = transforms
        self.return_masks = return_masks
        self.aux_target_hacks = aux_target_hacks

        # Cache for global flow mean (computed on first batch)
        self.global_flow_mean = None

    def _parse_filename(self, rgb_filename: str) -> tuple:
        """Parse RGB filename to extract dataset, case, and frame."""
        # Remove extension
        name_without_ext = os.path.splitext(rgb_filename)[0]

        # Parse format: dataset_case_frame (e.g., ldpolypvideo_001_00001)
        parts = name_without_ext.split('_')
        if len(parts) >= 3:
            dataset = parts[0]
            case = parts[1]
            frame = parts[2]
            return dataset, case, frame
        else:
            raise ValueError(f"Invalid filename format: {rgb_filename}. Expected format: dataset_case_frame.jpg")

    def _get_flow_frame_path(self, dataset: str, case: str, frame: str) -> str:
        """Get path for a specific flow frame."""
        flow_filename = f"{dataset}_{case}_{frame}.flo"
        return os.path.join(self.flow_root, flow_filename)

    def _load_stacked_flow(self, dataset: str, case: str, current_frame: str) -> np.ndarray:
        """
        Load and stack L flow frames according to the specified logic.

        Args:
            dataset: Dataset name
            case: Video case ID
            current_frame: Current frame number (5-digit string)

        Returns:
            Stacked flow array with shape (H, W, 2*L)
        """
        current_frame_num = int(current_frame)
        stacked_flows = []

        for i in range(self.flow_stack_length):
            target_frame_num = current_frame_num - i

            # If we don't have enough previous frames, use frame 00001
            if target_frame_num < 1:
                target_frame = "00001"
            else:
                target_frame = f"{target_frame_num:05d}"

            # Get flow file path
            flow_path = self._get_flow_frame_path(dataset, case, target_frame)

            if os.path.exists(flow_path):
                try:
                    # Read .flo file
                    flow_data = read_flo_file(flow_path)  # Shape: (H, W, 2)
                    stacked_flows.append(flow_data)
                except Exception as e:
                    print(f"Error loading flow file {flow_path}: {e}")
                    # Use zero flow as fallback
                    h, w = 480, 640  # Default size, will be updated later
                    if stacked_flows:
                        h, w = stacked_flows[0].shape[:2]
                    zero_flow = np.zeros((h, w, 2), dtype=np.float32)
                    stacked_flows.append(zero_flow)
            else:
                print(f"Warning: Flow file not found: {flow_path}")
                # Use zero flow as fallback
                h, w = 480, 640  # Default size, will be updated later
                if stacked_flows:
                    h, w = stacked_flows[0].shape[:2]
                zero_flow = np.zeros((h, w, 2), dtype=np.float32)
                stacked_flows.append(zero_flow)

        # Stack flows in chronological order (current frame first)
        # We collected from current to past, so the order is already correct
        # [current, current-1, current-2, ...] -> we want [current, current-1, current-2, ...]
        # No need to reverse since we want current frame first

        # Concatenate along channel dimension
        stacked_flow = np.concatenate(stacked_flows, axis=-1)  # Shape: (H, W, 2*L)

        return stacked_flow

    def _normalize_flow(self, flow: np.ndarray) -> np.ndarray:
        """
        Normalize flow by subtracting global mean.

        Args:
            flow: Flow array with shape (H, W, 2*L)

        Returns:
            Normalized flow array
        """
        # Compute global mean if not already computed
        if self.global_flow_mean is None:
            # For the first batch, compute mean across spatial dimensions
            # Shape: (1, 1, 2*L)
            self.global_flow_mean = np.mean(flow, axis=(0, 1), keepdims=True)

        # Subtract global mean
        normalized_flow = flow - self.global_flow_mean

        return normalized_flow

    def __getitem__(self, index: int) -> Tuple[Any, Any]:
        """Get RGB image, flow tensor, and target."""
        # Get image ID and target from COCO dataset
        img_id = self.ids[index]
        target = {'image_id': img_id, 'annotations': self.coco.loadAnns(self.coco.getAnnIds(imgIds=img_id))}

        # Load RGB image
        path = self.coco.loadImgs(img_id)[0]['file_name']
        rgb_img = Image.open(os.path.join(self.rgb_root, path)).convert('RGB')

        # Parse filename to get dataset, case, and frame information
        dataset, case, frame = self._parse_filename(path)

        # Load and process stacked flow
        try:
            # Load L stacked flow frames
            stacked_flow = self._load_stacked_flow(dataset, case, frame)

            # Normalize flow by subtracting global mean
            normalized_flow = self._normalize_flow(stacked_flow)

            # Convert to PIL Image for transforms
            # Normalize to 0-255 range for PIL compatibility
            flow_min, flow_max = normalized_flow.min(), normalized_flow.max()
            if flow_max > flow_min:
                flow_uint8 = ((normalized_flow - flow_min) / (flow_max - flow_min) * 255).astype(np.uint8)
            else:
                flow_uint8 = np.zeros_like(normalized_flow, dtype=np.uint8)

            flow_img = Image.fromarray(flow_uint8)

        except Exception as e:
            print(f"Error processing flow for {path}: {e}")
            # Create dummy flow image with same size as RGB
            w, h = rgb_img.size
            dummy_flow = np.zeros((h, w, self.flow_channels), dtype=np.uint8)
            flow_img = Image.fromarray(dummy_flow)

        # Apply transforms to both RGB and flow
        if self.transforms is not None:
            # Apply transforms to RGB image
            rgb_img, target = self.transforms(rgb_img, target)

            # Apply same spatial transforms to flow (but no color transforms)
            # For now, apply the same transforms - in practice, you might want to
            # apply only spatial transforms to flow
            flow_img, _ = self.transforms(flow_img, target)

        # Convert flow image back to tensor with original values
        if isinstance(flow_img, Image.Image):
            flow_array = np.array(flow_img).astype(np.float32)

            # Convert back to original flow range if we had normalized
            if 'flow_min' in locals() and 'flow_max' in locals() and flow_max > flow_min:
                flow_array = flow_array / 255.0 * (flow_max - flow_min) + flow_min

            # Ensure correct shape and convert to tensor
            if len(flow_array.shape) == 2:
                flow_tensor = torch.from_numpy(flow_array).unsqueeze(0).repeat(self.flow_channels, 1, 1)
            elif len(flow_array.shape) == 3:
                flow_tensor = torch.from_numpy(flow_array).permute(2, 0, 1)  # HWC to CHW
            else:
                flow_tensor = torch.from_numpy(flow_array)
        else:
            flow_tensor = flow_img

        # Ensure flow tensor has correct shape and channels
        if flow_tensor.shape[0] != self.flow_channels:
            if flow_tensor.shape[0] < self.flow_channels:
                # Pad with zeros
                padding = torch.zeros(self.flow_channels - flow_tensor.shape[0],
                                    flow_tensor.shape[1], flow_tensor.shape[2])
                flow_tensor = torch.cat([flow_tensor, padding], dim=0)
            else:
                # Truncate
                flow_tensor = flow_tensor[:self.flow_channels]

        # Process target
        target = self._process_target(target)

        # Return both RGB and flow images
        return (rgb_img, flow_tensor), target

    def _process_target(self, target):
        """Process target annotations."""
        # This is similar to the original COCO dataset processing
        # You may need to adapt this based on your specific requirements

        image_id = target["image_id"]
        target = {}
        target["image_id"] = image_id
        target["labels"] = []
        target["boxes"] = []
        target["area"] = []
        target["iscrowd"] = []

        for obj in target["annotations"]:
            if "bbox" in obj:
                # Convert bbox format if needed
                bbox = obj["bbox"]
                # COCO format is [x, y, width, height], convert to [x1, y1, x2, y2]
                bbox[2] += bbox[0]
                bbox[3] += bbox[1]
                target["boxes"].append(bbox)
                target["labels"].append(obj["category_id"])
                target["area"].append(obj["area"])
                target["iscrowd"].append(obj["iscrowd"])

        # Convert to tensors
        target["boxes"] = torch.as_tensor(target["boxes"], dtype=torch.float32)
        target["labels"] = torch.as_tensor(target["labels"], dtype=torch.int64)
        target["area"] = torch.as_tensor(target["area"], dtype=torch.float32)
        target["iscrowd"] = torch.as_tensor(target["iscrowd"], dtype=torch.int64)

        return target


def build_two_stream_coco(image_set, args):
    """Build two-stream COCO dataset."""
    root = Path(args.coco_path)
    mode = 'instances'

    # Support both COCO-style and custom dataset structures (like ldpolypvideo)
    # Check if dataset has custom structure (train/rgb, train/flow, etc.)
    has_custom_structure = False
    if (root / "train" / "rgb").exists() and (root / "train" / "flow").exists():
        has_custom_structure = True
        print(f"Detected custom dataset structure with separate rgb/flow directories")

    if has_custom_structure:
        # Custom structure like ldpolypvideo
        PATHS = {
            "train": (root / "train" / "rgb", root / "train" / "flow", root / "annotations" / f'{mode}_train.json'),
            "train_reg": (root / "train" / "rgb", root / "train" / "flow", root / "annotations" / f'{mode}_train.json'),
            "val": (root / "val" / "rgb", root / "val" / "flow", root / "annotations" / f'{mode}_val.json'),
            "eval_debug": (root / "val" / "rgb", root / "val" / "flow", root / "annotations" / f'{mode}_val.json'),
            "test": (root / "test" / "rgb", root / "test" / "flow", root / "annotations" / f'image_info_test.json'),
        }
    else:
        # Standard COCO structure
        PATHS = {
            "train": (root / "train2017", root / "train2017", root / "annotations" / f'{mode}_train2017.json'),
            "train_reg": (root / "train2017", root / "train2017", root / "annotations" / f'{mode}_train2017.json'),
            "val": (root / "val2017", root / "val2017", root / "annotations" / f'{mode}_val2017.json'),
            "eval_debug": (root / "val2017", root / "val2017", root / "annotations" / f'{mode}_val2017.json'),
            "test": (root / "test2017", root / "test2017", root / "annotations" / 'image_info_test-dev2017.json'),
        }

    # Get auxiliary target processing functions
    aux_target_hacks_list = get_aux_target_hacks_list(image_set, args)

    rgb_folder, flow_folder, ann_file = PATHS[image_set]

    # Get flow configuration
    flow_stack_length = getattr(args, 'flow_stack_length', 4)

    try:
        strong_aug = args.strong_aug
    except:
        strong_aug = False

    # Create two-stream dataset
    # Check if this is a medical dataset (ldpolypvideo/sun/cvc)
    is_medical_dataset = False
    dataset_name = str(root).lower()
    if any(name in dataset_name for name in ['ldpolypvideo', 'sun', 'cvc']):
        is_medical_dataset = True
        print(f"Detected medical dataset: {dataset_name}")

    if is_medical_dataset:
        # Use medical-specific transforms
        transforms = make_medical_transforms(
            image_set,
            input_size=(480, 480),  # Fixed resize to 480x480
            flip_p=0.5,  # 50% probability for horizontal flip
            rotation_p=0.5,  # 50% probability for rotation
            rotation_degrees=15,  # ±15 degrees rotation
        )
    else:
        # Use standard transforms
        transforms = make_coco_transforms(image_set, fix_size=args.fix_size, strong_aug=strong_aug, args=args)

    dataset = TwoStreamCocoDetection(
        rgb_root=rgb_folder,
        flow_root=flow_folder,
        ann_file=ann_file,
        flow_stack_length=flow_stack_length,
        transforms=transforms,
        return_masks=args.masks,
        aux_target_hacks=aux_target_hacks_list,
    )

    return dataset