"""
Augmentation modules for masks and images.

The mask augmentation is designed to make the model robust to
small variations in masks that may occur during inference.
"""

import random
from typing import Dict, Optional, Tuple

import cv2
import numpy as np
import torch
from omegaconf import DictConfig


class MaskAugmentation:
    """
    Augmentation for binary masks to improve robustness.

    只对mask边缘做小幅度扰动，让模型对边缘的微小变化具有鲁棒性。
    不做大幅度的随机变化（如随机孔洞、大范围形态学操作）。

    输入: (H, W) bool mask, True=可见区域
    输出: (H, W) bool mask, 经过增强
    """

    def __init__(self, config: DictConfig):
        """
        Args:
            config: Mask augmentation configuration
        """
        self.enabled = config.get("enabled", True)

        # Edge perturbation config (小幅度边缘扰动)
        self.edge_cfg = config.get("edge_perturbation", {})
        # 默认值：非常小的扰动
        self.noise_std = self.edge_cfg.get("noise_std", 1.0)  # 像素位移标准差
        self.edge_width = self.edge_cfg.get("edge_width", 3)  # 受影响的边缘宽度

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply small edge perturbation to binary mask.

        Args:
            mask: Binary mask (H, W), bool or uint8

        Returns:
            Augmented binary mask (H, W), bool
        """
        if not self.enabled:
            return mask.astype(bool) if mask.dtype != bool else mask

        # Convert to uint8 for cv2 operations
        mask_uint8 = (mask > 0).astype(np.uint8) * 255

        # Always apply small edge perturbation (no probability)
        mask_uint8 = self._apply_edge_perturbation(mask_uint8)

        # Convert back to bool
        return mask_uint8 > 127

    def _apply_edge_perturbation(self, mask: np.ndarray) -> np.ndarray:
        """
        对mask边缘添加小幅度扰动。

        只影响边缘附近的像素，内部区域保持不变。
        """
        # Find edges of the binary mask
        edges = cv2.Canny(mask, 50, 150)
        edge_coords = np.where(edges > 0)

        if len(edge_coords[0]) == 0:
            return mask

        h, w = mask.shape[:2]

        # Create displacement field (only near edges)
        dx = np.zeros((h, w), dtype=np.float32)
        dy = np.zeros((h, w), dtype=np.float32)

        # Dilate edges to get the region to perturb
        kernel_size = self.edge_width * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        edge_region = cv2.dilate(edges, kernel, iterations=1)
        edge_mask = edge_region > 0

        # Generate small random displacement only for edge region
        noise_x = np.random.normal(0, self.noise_std, (h, w)).astype(np.float32)
        noise_y = np.random.normal(0, self.noise_std, (h, w)).astype(np.float32)

        dx[edge_mask] = noise_x[edge_mask]
        dy[edge_mask] = noise_y[edge_mask]

        # Smooth the displacement field for natural-looking perturbation
        dx = cv2.GaussianBlur(dx, (5, 5), 1)
        dy = cv2.GaussianBlur(dy, (5, 5), 1)

        # Apply displacement
        map_x = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0) + dx
        map_y = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1) + dy

        result = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST)
        return result


class ImageAugmentation:
    """
    Light augmentation for target images.

    Only applies subtle lighting variations since we're overfitting
    to a single scene.
    """

    def __init__(self, config: DictConfig):
        """
        Args:
            config: Image augmentation configuration
        """
        self.enabled = config.get("enabled", True)
        self.color_jitter_cfg = config.get("color_jitter", {})

    def __call__(self, image: np.ndarray) -> np.ndarray:
        """
        Apply augmentations to image.

        Args:
            image: Target image (HWC, uint8, BGR)

        Returns:
            Augmented image
        """
        if not self.enabled:
            return image

        img = image.copy().astype(np.float32)

        # Apply color jitter
        if self.color_jitter_cfg.get("enabled", False):
            if random.random() < self.color_jitter_cfg.get("prob", 0.5):
                img = self._apply_color_jitter(img)

        return np.clip(img, 0, 255).astype(np.uint8)

    def _apply_color_jitter(self, img: np.ndarray) -> np.ndarray:
        """Apply color jitter (brightness, contrast, saturation, hue)."""
        brightness = self.color_jitter_cfg.get("brightness", 0.1)
        contrast = self.color_jitter_cfg.get("contrast", 0.1)
        saturation = self.color_jitter_cfg.get("saturation", 0.05)
        hue = self.color_jitter_cfg.get("hue", 0.02)

        # Brightness
        if brightness > 0:
            factor = random.uniform(1 - brightness, 1 + brightness)
            img = img * factor

        # Contrast
        if contrast > 0:
            factor = random.uniform(1 - contrast, 1 + contrast)
            mean = img.mean()
            img = (img - mean) * factor + mean

        # Saturation and Hue (convert to HSV)
        if saturation > 0 or hue > 0:
            img_uint8 = np.clip(img, 0, 255).astype(np.uint8)
            hsv = cv2.cvtColor(img_uint8, cv2.COLOR_BGR2HSV).astype(np.float32)

            if saturation > 0:
                factor = random.uniform(1 - saturation, 1 + saturation)
                hsv[:, :, 1] = hsv[:, :, 1] * factor

            if hue > 0:
                shift = random.uniform(-hue, hue) * 180
                hsv[:, :, 0] = (hsv[:, :, 0] + shift) % 180

            hsv = np.clip(hsv, 0, [180, 255, 255]).astype(np.uint8)
            img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)

        return img


def apply_augmentations_torch(
    image: torch.Tensor,
    mask: torch.Tensor,
    mask_aug: Optional[MaskAugmentation] = None,
    img_aug: Optional[ImageAugmentation] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Apply augmentations to torch tensors.

    Args:
        image: Image tensor (C, H, W) or (B, C, H, W), normalized to [-1, 1]
        mask: Mask tensor (1, H, W) or (B, 1, H, W), float (1.0=visible)
        mask_aug: Mask augmentation
        img_aug: Image augmentation

    Returns:
        Tuple of (augmented_image, augmented_condition, augmented_mask)
    """
    device = image.device
    had_batch = image.dim() == 4

    # Convert image to numpy
    def image_to_numpy(t: torch.Tensor) -> np.ndarray:
        """Convert image tensor to numpy (HWC, uint8)."""
        if t.dim() == 4:
            t = t[0]
        t = ((t + 1) * 127.5).clamp(0, 255)
        t = t.permute(1, 2, 0).cpu().numpy().astype(np.uint8)
        return t

    def mask_to_numpy(t: torch.Tensor) -> np.ndarray:
        """Convert mask tensor to numpy bool."""
        if t.dim() == 4:
            t = t[0]
        if t.dim() == 3:
            t = t[0]  # Remove channel dim
        return (t > 0.5).cpu().numpy()

    def numpy_image_to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
        """Convert numpy image to tensor."""
        t = torch.from_numpy(arr).float()
        t = t.permute(2, 0, 1)  # HWC -> CHW
        t = (t / 127.5) - 1  # [0, 255] -> [-1, 1]
        return t.to(device)

    def numpy_mask_to_tensor(arr: np.ndarray, device: torch.device) -> torch.Tensor:
        """Convert numpy bool mask to tensor."""
        t = torch.from_numpy(arr.astype(np.float32)).unsqueeze(0)
        return t.to(device)

    img_np = image_to_numpy(image)
    mask_np = mask_to_numpy(mask)

    if mask_aug is not None:
        mask_np = mask_aug(mask_np)

    if img_aug is not None:
        img_np = img_aug(img_np)

    # Generate condition
    mask_3ch = np.stack([mask_np] * 3, axis=-1)
    condition_np = img_np * mask_3ch

    img_out = numpy_image_to_tensor(img_np, device)
    condition_out = numpy_image_to_tensor(condition_np, device)
    mask_out = numpy_mask_to_tensor(mask_np, device)

    if had_batch:
        img_out = img_out.unsqueeze(0)
        condition_out = condition_out.unsqueeze(0)
        mask_out = mask_out.unsqueeze(0)

    return img_out, condition_out, mask_out
