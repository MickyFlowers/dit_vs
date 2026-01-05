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

# Disable OpenCV threading to avoid issues with DataLoader multiprocessing
cv2.setNumThreads(0)


class MaskAugmentation:
    """
    Augmentation for binary masks to improve robustness.

    模拟图像分割可能存在的边缘偏差，包括：
    - 边缘像素位移
    - 随机膨胀/腐蚀
    - 边缘模糊+阈值化
    - 轮廓点抖动
    - 非均匀形态学操作

    输入: (H, W) bool mask, True=可见区域
    输出: (H, W) bool mask, 经过增强
    """

    def __init__(self, config: DictConfig):
        """
        Args:
            config: Mask augmentation configuration
        """
        self.enabled = config.get("enabled", True)

        # Edge perturbation config (边缘像素位移)
        self.edge_cfg = config.get("edge_perturbation", {})
        self.edge_noise_std = self.edge_cfg.get("noise_std", 1.0)
        self.edge_width = self.edge_cfg.get("edge_width", 3)
        self.edge_prob = self.edge_cfg.get("prob", 0.5)

        # Morphology config (形态学操作：膨胀/腐蚀)
        self.morph_cfg = config.get("morphology", {})
        self.morph_prob = self.morph_cfg.get("prob", 0.5)
        self.morph_kernel_range = self.morph_cfg.get("kernel_range", [1, 5])

        # Blur threshold config (边缘模糊+阈值)
        self.blur_cfg = config.get("blur_threshold", {})
        self.blur_prob = self.blur_cfg.get("prob", 0.3)
        self.blur_kernel_range = self.blur_cfg.get("kernel_range", [3, 9])
        self.threshold_range = self.blur_cfg.get("threshold_range", [0.3, 0.7])

        # Contour jitter config (轮廓点抖动)
        self.contour_cfg = config.get("contour_jitter", {})
        self.contour_prob = self.contour_cfg.get("prob", 0.3)
        self.contour_noise_std = self.contour_cfg.get("noise_std", 2.0)

        # Elastic deformation config (弹性变形)
        self.elastic_cfg = config.get("elastic_deform", {})
        self.elastic_prob = self.elastic_cfg.get("prob", 0.3)
        self.elastic_alpha = self.elastic_cfg.get("alpha", 10.0)
        self.elastic_sigma = self.elastic_cfg.get("sigma", 3.0)

    def __call__(self, mask: np.ndarray) -> np.ndarray:
        """
        Apply random edge augmentation to binary mask.

        Args:
            mask: Binary mask (H, W), bool or uint8

        Returns:
            Augmented binary mask (H, W), bool
        """
        if not self.enabled:
            return mask.astype(bool) if mask.dtype != bool else mask

        # Convert to uint8 for cv2 operations
        mask_uint8 = (mask > 0).astype(np.uint8) * 255

        # 随机选择并应用增强方法
        augmentations = []

        if random.random() < self.edge_prob:
            augmentations.append(('edge_perturbation', self._apply_edge_perturbation))

        if random.random() < self.morph_prob:
            augmentations.append(('morphology', self._apply_morphology))

        if random.random() < self.blur_prob:
            augmentations.append(('blur_threshold', self._apply_blur_threshold))

        if random.random() < self.contour_prob:
            augmentations.append(('contour_jitter', self._apply_contour_jitter))

        if random.random() < self.elastic_prob:
            augmentations.append(('elastic_deform', self._apply_elastic_deform))

        # 随机打乱顺序并应用
        random.shuffle(augmentations)
        for name, aug_fn in augmentations:
            mask_uint8 = aug_fn(mask_uint8)

        # Convert back to bool
        return mask_uint8 > 127

    def _apply_edge_perturbation(self, mask: np.ndarray) -> np.ndarray:
        """
        对mask边缘添加像素位移扰动。
        只影响边缘附近的像素，内部区域保持不变。
        """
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
        noise_x = np.random.normal(0, self.edge_noise_std, (h, w)).astype(np.float32)
        noise_y = np.random.normal(0, self.edge_noise_std, (h, w)).astype(np.float32)

        dx[edge_mask] = noise_x[edge_mask]
        dy[edge_mask] = noise_y[edge_mask]

        # Smooth the displacement field
        dx = cv2.GaussianBlur(dx, (5, 5), 1)
        dy = cv2.GaussianBlur(dy, (5, 5), 1)

        # Apply displacement
        map_x = np.arange(w, dtype=np.float32)[None, :].repeat(h, axis=0) + dx
        map_y = np.arange(h, dtype=np.float32)[:, None].repeat(w, axis=1) + dy

        result = cv2.remap(mask, map_x, map_y, cv2.INTER_NEAREST)
        return result

    def _apply_morphology(self, mask: np.ndarray) -> np.ndarray:
        """
        随机应用膨胀或腐蚀操作。
        可以使用不同形状的结构元素。
        """
        # 随机选择kernel大小
        k_min, k_max = self.morph_kernel_range
        kernel_size = random.randint(k_min, k_max)
        if kernel_size % 2 == 0:
            kernel_size += 1  # 确保是奇数

        # 随机选择结构元素形状
        shape = random.choice([cv2.MORPH_ELLIPSE, cv2.MORPH_RECT, cv2.MORPH_CROSS])
        kernel = cv2.getStructuringElement(shape, (kernel_size, kernel_size))

        # 随机选择膨胀或腐蚀
        if random.random() < 0.5:
            result = cv2.dilate(mask, kernel, iterations=1)
        else:
            result = cv2.erode(mask, kernel, iterations=1)

        return result

    def _apply_blur_threshold(self, mask: np.ndarray) -> np.ndarray:
        """
        对mask边缘进行模糊后重新阈值化。
        产生自然的边缘收缩/扩张效果。
        """
        # 找到边缘区域
        edges = cv2.Canny(mask, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        edge_region = cv2.dilate(edges, kernel, iterations=1)

        # 随机模糊kernel大小
        k_min, k_max = self.blur_kernel_range
        blur_size = random.randint(k_min, k_max)
        if blur_size % 2 == 0:
            blur_size += 1

        # 对整个mask进行模糊
        blurred = cv2.GaussianBlur(mask.astype(np.float32), (blur_size, blur_size), 0)

        # 随机阈值
        t_min, t_max = self.threshold_range
        threshold = random.uniform(t_min, t_max) * 255

        # 重新阈值化
        new_mask = (blurred > threshold).astype(np.uint8) * 255

        # 只在边缘区域应用变化，内部保持不变
        result = mask.copy()
        result[edge_region > 0] = new_mask[edge_region > 0]

        return result

    def _apply_contour_jitter(self, mask: np.ndarray) -> np.ndarray:
        """
        对轮廓点进行随机抖动。
        沿法向量方向偏移轮廓点，产生自然的边缘波动。
        """
        # 找到轮廓
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

        if not contours:
            return mask

        result = np.zeros_like(mask)

        for contour in contours:
            if len(contour) < 10:
                cv2.drawContours(result, [contour], -1, 255, -1)
                continue

            # 对轮廓点添加噪声
            contour = contour.astype(np.float32)
            noise = np.random.normal(0, self.contour_noise_std, contour.shape).astype(np.float32)

            # 平滑噪声使其更连续
            noise_smooth = np.zeros_like(noise)
            window = 5
            for i in range(len(noise)):
                start = max(0, i - window)
                end = min(len(noise), i + window + 1)
                noise_smooth[i] = noise[start:end].mean(axis=0)

            new_contour = contour + noise_smooth
            new_contour = new_contour.astype(np.int32)

            # 确保点在图像范围内
            h, w = mask.shape[:2]
            new_contour[:, :, 0] = np.clip(new_contour[:, :, 0], 0, w - 1)
            new_contour[:, :, 1] = np.clip(new_contour[:, :, 1], 0, h - 1)

            cv2.drawContours(result, [new_contour], -1, 255, -1)

        return result

    def _apply_elastic_deform(self, mask: np.ndarray) -> np.ndarray:
        """
        对边缘区域应用弹性变形。
        使用随机位移场产生平滑的边缘变化。
        """
        h, w = mask.shape[:2]

        # 找到边缘区域
        edges = cv2.Canny(mask, 50, 150)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
        edge_region = cv2.dilate(edges, kernel, iterations=1)
        edge_mask = edge_region > 0

        # 生成随机位移场
        dx = np.random.randn(h, w).astype(np.float32)
        dy = np.random.randn(h, w).astype(np.float32)

        # 高斯平滑位移场
        sigma = self.elastic_sigma
        dx = cv2.GaussianBlur(dx, (0, 0), sigma) * self.elastic_alpha
        dy = cv2.GaussianBlur(dy, (0, 0), sigma) * self.elastic_alpha

        # 只在边缘区域应用位移
        dx_masked = np.zeros_like(dx)
        dy_masked = np.zeros_like(dy)
        dx_masked[edge_mask] = dx[edge_mask]
        dy_masked[edge_mask] = dy[edge_mask]

        # 平滑过渡
        dx_masked = cv2.GaussianBlur(dx_masked, (11, 11), 3)
        dy_masked = cv2.GaussianBlur(dy_masked, (11, 11), 3)

        # 创建映射
        x, y = np.meshgrid(np.arange(w), np.arange(h))
        map_x = (x + dx_masked).astype(np.float32)
        map_y = (y + dy_masked).astype(np.float32)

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
