"""
Dataset for mask-conditioned image generation (inpainting style).

数据格式:
- image: 目标完整图像 (H, W, 3), BGR, uint8
- mask: 布尔掩码 (H, W), bool
  - True: 可见区域（需要保留）
  - False: 需要生成的区域

条件生成:
- condition = image * mask (可见部分，其余为黑色)
- target = image (完整图像)
"""

import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from omegaconf import DictConfig
from torch.utils.data import Dataset

# Disable OpenCV threading to avoid issues with DataLoader multiprocessing
cv2.setNumThreads(0)

from .augmentation import ImageAugmentation, MaskAugmentation
from .lmdb_storage import LMDBStorage


class Seg2ImgDataset(Dataset):
    """
    Dataset for mask-conditioned image generation.

    数据来源:
    - LMDB database (推荐，快速)
    - 图像目录 + mask目录

    返回:
    - image: 完整目标图像
    - condition: image * mask (可见部分)
    - mask: 布尔掩码 (可选)
    """

    def __init__(
        self,
        config: DictConfig,
        split: str = "train",
        transform: bool = True,
    ):
        """
        Args:
            config: Data configuration
            split: 'train' or 'val'
            transform: Whether to apply augmentations
        """
        self.config = config
        self.split = split
        self.transform = transform and split == "train"

        # Resolution
        self.target_height = config.dataset.train_height
        self.target_width = config.dataset.train_width

        # Initialize augmentations
        if self.transform:
            self.mask_aug = MaskAugmentation(config.mask_augmentation)
            self.img_aug = ImageAugmentation(config.image_augmentation)
        else:
            self.mask_aug = None
            self.img_aug = None

        # Load data
        self.samples = []
        self._load_data()

        # Split data
        self._apply_split()

    def _load_data(self):
        """Load data from LMDB or directories."""
        lmdb_path = Path(self.config.dataset.lmdb_dir)

        if lmdb_path.exists():
            # Load from LMDB - delay opening until first access for multiprocessing safety
            self.lmdb_path = str(lmdb_path)
            self.storage = None  # Will be opened lazily in each worker
            self.use_lmdb = True
            # Get length by temporarily opening
            temp_storage = LMDBStorage(self.lmdb_path, readonly=True)
            temp_storage.open()
            self.total_samples = len(temp_storage)
            temp_storage.close()
        else:
            # Load from directories
            self.use_lmdb = False
            data_dir = Path(self.config.dataset.data_dir)

            image_dir = data_dir / "images"
            mask_dir = data_dir / "masks"

            if not image_dir.exists() or not mask_dir.exists():
                raise FileNotFoundError(
                    f"Data directories not found. Expected:\n"
                    f"  {image_dir}\n"
                    f"  {mask_dir}\n"
                    f"Or create LMDB at: {lmdb_path}"
                )

            # Find image files
            image_files = sorted(
                list(image_dir.glob("*.png")) +
                list(image_dir.glob("*.jpg")) +
                list(image_dir.glob("*.jpeg"))
            )

            for img_path in image_files:
                # Find corresponding mask
                mask_path = None
                for ext in [".png", ".jpg", ".jpeg"]:
                    candidate = mask_dir / f"{img_path.stem}{ext}"
                    if candidate.exists():
                        mask_path = candidate
                        break

                if mask_path is not None:
                    self.samples.append({
                        "image_path": str(img_path),
                        "mask_path": str(mask_path),
                    })

            self.total_samples = len(self.samples)

        if self.total_samples == 0:
            raise ValueError("No samples found in dataset")

    def _apply_split(self):
        """Apply train/val split."""
        train_ratio = self.config.dataset.train_ratio

        # Create deterministic split
        all_indices = list(range(self.total_samples))
        random.seed(42)  # Fixed seed for reproducibility
        random.shuffle(all_indices)

        split_idx = int(len(all_indices) * train_ratio)

        if self.split == "train":
            self.indices = all_indices[:split_idx]
        else:
            self.indices = all_indices[split_idx:]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sample.

        Returns:
            Dictionary with:
                'image': Target image tensor (C, H, W), normalized to [-1, 1]
                'condition': Masked image tensor (C, H, W), normalized to [-1, 1]
                             (image * mask, visible regions only)
                'mask': Binary mask tensor (1, H, W), float (1.0=visible, 0.0=to generate)
        """
        real_idx = self.indices[idx]

        # Load data
        if self.use_lmdb:
            # Lazy open LMDB for multiprocessing safety (each worker opens its own)
            if self.storage is None:
                self.storage = LMDBStorage(self.lmdb_path, readonly=True)
                self.storage.open()
            data = self.storage.get_sample(real_idx)
            image = data["image"]  # (H, W, 3), BGR, uint8
            mask = data["mask"]    # (H, W), bool
        else:
            sample = self.samples[real_idx]
            image = cv2.imread(sample["image_path"])
            mask_raw = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
            mask = mask_raw > 127  # Convert to bool

        # Ensure 3 channels for image
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        # Resize to target resolution
        image = cv2.resize(
            image, (self.target_width, self.target_height),
            interpolation=cv2.INTER_LINEAR
        )
        mask = cv2.resize(
            mask.astype(np.uint8), (self.target_width, self.target_height),
            interpolation=cv2.INTER_NEAREST  # Preserve binary values
        ) > 0  # Convert back to bool

        # Apply augmentations
        # Note: Only mask is augmented to simulate segmentation errors.
        # Image (target) stays original so VAE and DiT learn the same distribution.
        # Condition = original_image * augmented_mask
        if self.transform:
            if self.mask_aug is not None:
                mask = self.mask_aug(mask)
            # Image augmentation is applied only to the condition, not the target
            # This is handled below when generating condition

        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        # Generate condition: image * mask (visible parts only)
        # Apply image augmentation only to condition if enabled
        if self.transform and self.img_aug is not None:
            # Augment the visible part of condition (simulates lighting variations in input)
            condition_img = self.img_aug(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            condition_img = cv2.cvtColor(condition_img, cv2.COLOR_BGR2RGB)
        else:
            condition_img = image

        mask_3ch = np.stack([mask] * 3, axis=-1)  # (H, W, 3)
        condition = condition_img * mask_3ch  # Black where mask is False

        # Convert to tensor and normalize to [-1, 1]
        image = torch.from_numpy(image).float().permute(2, 0, 1)
        image = (image / 127.5) - 1.0

        condition = torch.from_numpy(condition).float().permute(2, 0, 1)
        condition = (condition / 127.5) - 1.0

        # Mask tensor (1, H, W)
        mask_tensor = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)

        return {
            "image": image,
            "condition": condition,
            "mask": mask_tensor,
        }

    def get_raw_sample(self, idx: int) -> Dict[str, np.ndarray]:
        """
        Get raw sample without augmentation or normalization.

        Returns:
            Dictionary with:
            - 'image': (H, W, 3), BGR, uint8
            - 'mask': (H, W), bool
            - 'condition': (H, W, 3), BGR, uint8 (image * mask)
        """
        real_idx = self.indices[idx]

        if self.use_lmdb:
            data = self.storage.get_sample(real_idx)
            image = data["image"]
            mask = data["mask"]
        else:
            sample = self.samples[real_idx]
            image = cv2.imread(sample["image_path"])
            mask_raw = cv2.imread(sample["mask_path"], cv2.IMREAD_GRAYSCALE)
            mask = mask_raw > 127

        # Generate condition
        mask_3ch = np.stack([mask] * 3, axis=-1)
        condition = image * mask_3ch

        return {
            "image": image,
            "mask": mask,
            "condition": condition,
        }


def create_data_loaders(
    config: DictConfig,
    distributed: bool = False,
    rank: int = 0,
    world_size: int = 1,
) -> Tuple[torch.utils.data.DataLoader, torch.utils.data.DataLoader]:
    """
    Create train and validation data loaders.

    Args:
        config: Data configuration
        distributed: Whether to use distributed training
        rank: Process rank for distributed training
        world_size: Total number of processes

    Returns:
        Tuple of (train_loader, val_loader)
    """
    train_dataset = Seg2ImgDataset(config, split="train", transform=True)
    val_dataset = Seg2ImgDataset(config, split="val", transform=False)

    # Samplers for distributed training
    if distributed:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=True,
        )
        val_sampler = torch.utils.data.distributed.DistributedSampler(
            val_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
        )
    else:
        train_sampler = None
        val_sampler = None

    loader_config = config.dataloader

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=loader_config.batch_size,
        shuffle=(train_sampler is None),
        sampler=train_sampler,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        persistent_workers=loader_config.persistent_workers if loader_config.num_workers > 0 else False,
        prefetch_factor=loader_config.prefetch_factor if loader_config.num_workers > 0 else None,
        drop_last=True,
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=loader_config.batch_size,
        shuffle=False,
        sampler=val_sampler,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        persistent_workers=loader_config.persistent_workers if loader_config.num_workers > 0 else False,
        prefetch_factor=loader_config.prefetch_factor if loader_config.num_workers > 0 else None,
        drop_last=False,
    )

    return train_loader, val_loader
