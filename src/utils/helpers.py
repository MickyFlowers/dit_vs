"""
Utility functions for image processing and data handling.
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch


def save_image_cv2(
    image: np.ndarray,
    path: Union[str, Path],
    create_dir: bool = True,
) -> None:
    """
    Save image using cv2.

    Args:
        image: Image array (HWC, uint8, BGR)
        path: Output file path
        create_dir: Whether to create parent directories
    """
    path = Path(path)
    if create_dir:
        path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), image)


def load_image_cv2(
    path: Union[str, Path],
    color: bool = True,
) -> np.ndarray:
    """
    Load image using cv2.

    Args:
        path: Image file path
        color: Whether to load as color image

    Returns:
        Image array (HWC, uint8, BGR if color)
    """
    flag = cv2.IMREAD_COLOR if color else cv2.IMREAD_GRAYSCALE
    image = cv2.imread(str(path), flag)
    if image is None:
        raise ValueError(f"Could not load image: {path}")
    return image


def tensor_to_image(
    tensor: torch.Tensor,
    denormalize: bool = True,
    to_bgr: bool = True,
) -> np.ndarray:
    """
    Convert tensor to numpy image.

    Args:
        tensor: Image tensor (C, H, W) or (B, C, H, W), normalized to [-1, 1]
        denormalize: Whether to denormalize from [-1, 1]
        to_bgr: Whether to convert RGB to BGR

    Returns:
        Image array (H, W, C), uint8
    """
    if tensor.dim() == 4:
        tensor = tensor[0]

    # Denormalize
    if denormalize:
        tensor = ((tensor + 1) / 2).clamp(0, 1)

    # To numpy
    image = tensor.permute(1, 2, 0).cpu().numpy()
    image = (image * 255).astype(np.uint8)

    # RGB to BGR
    if to_bgr and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

    return image


def image_to_tensor(
    image: np.ndarray,
    normalize: bool = True,
    from_bgr: bool = True,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Convert numpy image to tensor.

    Args:
        image: Image array (H, W, C), uint8
        normalize: Whether to normalize to [-1, 1]
        from_bgr: Whether to convert BGR to RGB
        device: Target device

    Returns:
        Image tensor (C, H, W)
    """
    # BGR to RGB
    if from_bgr and len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # To tensor
    tensor = torch.from_numpy(image).float()

    # Ensure 3D
    if tensor.dim() == 2:
        tensor = tensor.unsqueeze(-1).repeat(1, 1, 3)

    tensor = tensor.permute(2, 0, 1)

    # Normalize
    if normalize:
        tensor = (tensor / 127.5) - 1.0

    if device is not None:
        tensor = tensor.to(device)

    return tensor


def create_comparison_grid(
    images: List[np.ndarray],
    titles: Optional[List[str]] = None,
    ncols: int = 3,
    padding: int = 10,
    title_height: int = 30,
    font_scale: float = 0.6,
) -> np.ndarray:
    """
    Create a comparison grid of images.

    Args:
        images: List of images (HWC, uint8)
        titles: Optional titles for each image
        ncols: Number of columns
        padding: Padding between images
        title_height: Height for title text
        font_scale: Font scale for titles

    Returns:
        Grid image (HWC, uint8)
    """
    if len(images) == 0:
        raise ValueError("No images provided")

    # Get image dimensions
    h, w = images[0].shape[:2]
    channels = images[0].shape[2] if len(images[0].shape) == 3 else 1

    # Calculate grid dimensions
    nrows = (len(images) + ncols - 1) // ncols
    grid_h = nrows * (h + title_height + padding) + padding
    grid_w = ncols * (w + padding) + padding

    # Create grid
    if channels == 1:
        grid = np.ones((grid_h, grid_w), dtype=np.uint8) * 255
    else:
        grid = np.ones((grid_h, grid_w, channels), dtype=np.uint8) * 255

    # Place images
    for idx, img in enumerate(images):
        row = idx // ncols
        col = idx % ncols

        y = row * (h + title_height + padding) + padding + title_height
        x = col * (w + padding) + padding

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        grid[y:y+h, x:x+w] = img

        # Add title
        if titles is not None and idx < len(titles):
            title_y = y - 5
            cv2.putText(
                grid, titles[idx],
                (x, title_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                font_scale, (0, 0, 0), 1
            )

    return grid


def resize_to_multiple(
    image: np.ndarray,
    multiple: int = 8,
    interpolation: int = cv2.INTER_LINEAR,
) -> np.ndarray:
    """
    Resize image so dimensions are multiples of given value.

    Args:
        image: Input image (HWC)
        multiple: Dimension multiple
        interpolation: cv2 interpolation method

    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    new_h = ((h + multiple - 1) // multiple) * multiple
    new_w = ((w + multiple - 1) // multiple) * multiple

    if new_h != h or new_w != w:
        image = cv2.resize(image, (new_w, new_h), interpolation=interpolation)

    return image


def prepare_segmentation_from_camera(
    frame: np.ndarray,
    segmentation_model=None,
    target_size: Optional[Tuple[int, int]] = None,
) -> np.ndarray:
    """
    Prepare segmentation from camera frame.

    This is a placeholder for integration with a segmentation model.

    Args:
        frame: Camera frame (HWC, uint8, BGR)
        segmentation_model: Optional segmentation model
        target_size: Target size (height, width)

    Returns:
        Segmentation mask (HWC, uint8)
    """
    # If no model provided, just return resized frame as placeholder
    if segmentation_model is None:
        if target_size is not None:
            return cv2.resize(
                frame, (target_size[1], target_size[0]),
                interpolation=cv2.INTER_NEAREST
            )
        return frame

    # TODO: Integrate with actual segmentation model
    # segmentation = segmentation_model(frame)
    # return segmentation

    raise NotImplementedError("Segmentation model integration not implemented")


class ImageCache:
    """
    Simple in-memory cache for loaded images.

    Useful for repeated access to the same images during training.
    """

    def __init__(self, max_size: int = 1000):
        """
        Args:
            max_size: Maximum number of images to cache
        """
        self.max_size = max_size
        self.cache = {}
        self.access_order = []

    def get(self, key: str) -> Optional[np.ndarray]:
        """Get image from cache."""
        if key in self.cache:
            # Move to end of access order
            self.access_order.remove(key)
            self.access_order.append(key)
            return self.cache[key]
        return None

    def put(self, key: str, image: np.ndarray):
        """Put image in cache."""
        if key in self.cache:
            self.access_order.remove(key)
        elif len(self.cache) >= self.max_size:
            # Remove oldest
            oldest = self.access_order.pop(0)
            del self.cache[oldest]

        self.cache[key] = image
        self.access_order.append(key)

    def clear(self):
        """Clear cache."""
        self.cache.clear()
        self.access_order.clear()
