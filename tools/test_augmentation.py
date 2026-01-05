#!/usr/bin/env python3
"""
测试 mask augmentation 的可视化脚本

用法:
    python test_augmentation.py

输出保存到 test_outputs/ 目录
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from omegaconf import OmegaConf
from src.data.augmentation import MaskAugmentation, ImageAugmentation


def create_comparison_image(
    original_image: np.ndarray,
    original_mask: np.ndarray,
    augmented_mask: np.ndarray,
    original_condition: np.ndarray,
    augmented_condition: np.ndarray,
    title: str = "",
) -> np.ndarray:
    """
    创建对比图像，展示原始和增强后的效果
    """
    h, w = original_image.shape[:2]

    # 将mask转换为3通道用于显示
    def mask_to_vis(mask):
        if mask.dtype == bool:
            mask = mask.astype(np.uint8) * 255
        return cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    orig_mask_vis = mask_to_vis(original_mask)
    aug_mask_vis = mask_to_vis(augmented_mask)

    # 计算mask差异
    orig_mask_uint8 = (original_mask > 0).astype(np.uint8) * 255
    aug_mask_uint8 = (augmented_mask > 0).astype(np.uint8) * 255

    # 差异可视化：红色=移除的区域，绿色=新增的区域
    diff_vis = np.zeros((h, w, 3), dtype=np.uint8)
    removed = (orig_mask_uint8 > 0) & (aug_mask_uint8 == 0)
    added = (orig_mask_uint8 == 0) & (aug_mask_uint8 > 0)
    diff_vis[removed] = [0, 0, 255]  # 红色
    diff_vis[added] = [0, 255, 0]    # 绿色

    # 第一行：原始
    row1 = np.hstack([original_image, orig_mask_vis, original_condition])

    # 第二行：增强后
    row2 = np.hstack([original_image, aug_mask_vis, augmented_condition])

    # 第三行：差异
    empty = np.zeros_like(original_image)
    row3 = np.hstack([empty, diff_vis, empty])

    # 添加标签
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.5
    color = (255, 255, 255)
    thickness = 1

    cv2.putText(row1, "Original Image", (10, 20), font, font_scale, color, thickness)
    cv2.putText(row1, "Original Mask", (w + 10, 20), font, font_scale, color, thickness)
    cv2.putText(row1, "Original Condition", (2*w + 10, 20), font, font_scale, color, thickness)

    cv2.putText(row2, "Original Image", (10, 20), font, font_scale, color, thickness)
    cv2.putText(row2, f"Aug Mask ({title})", (w + 10, 20), font, font_scale, color, thickness)
    cv2.putText(row2, "Aug Condition", (2*w + 10, 20), font, font_scale, color, thickness)

    cv2.putText(row3, "", (10, 20), font, font_scale, color, thickness)
    cv2.putText(row3, "Diff (R=removed, G=added)", (w + 10, 20), font, font_scale, color, thickness)

    combined = np.vstack([row1, row2, row3])
    return combined


def test_individual_augmentations(
    data_dir: str,
    output_dir: str = "test_outputs",
    num_samples: int = 3,
):
    """
    分别测试每种mask增强方法
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir) / "individual"
    output_path.mkdir(parents=True, exist_ok=True)

    image_dir = data_path / "image"
    mask_dir = data_path / "mask"

    # 定义每种增强方法的单独配置
    aug_configs = {
        "edge_perturbation": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 1.0, "noise_std": 2.0, "edge_width": 5},
            "morphology": {"prob": 0.0},
            "blur_threshold": {"prob": 0.0},
            "contour_jitter": {"prob": 0.0},
            "elastic_deform": {"prob": 0.0},
        }),
        "morphology_dilate": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.0},
            "morphology": {"prob": 1.0, "kernel_range": [3, 7]},
            "blur_threshold": {"prob": 0.0},
            "contour_jitter": {"prob": 0.0},
            "elastic_deform": {"prob": 0.0},
        }),
        "blur_threshold": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.0},
            "morphology": {"prob": 0.0},
            "blur_threshold": {"prob": 1.0, "kernel_range": [5, 11], "threshold_range": [0.3, 0.7]},
            "contour_jitter": {"prob": 0.0},
            "elastic_deform": {"prob": 0.0},
        }),
        "contour_jitter": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.0},
            "morphology": {"prob": 0.0},
            "blur_threshold": {"prob": 0.0},
            "contour_jitter": {"prob": 1.0, "noise_std": 3.0},
            "elastic_deform": {"prob": 0.0},
        }),
        "elastic_deform": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.0},
            "morphology": {"prob": 0.0},
            "blur_threshold": {"prob": 0.0},
            "contour_jitter": {"prob": 0.0},
            "elastic_deform": {"prob": 1.0, "alpha": 15.0, "sigma": 4.0},
        }),
    }

    image_files = sorted(list(image_dir.glob("*.png")))[:num_samples]

    print(f"Testing individual augmentations on {len(image_files)} samples")
    print(f"Output directory: {output_path}")

    for img_file in image_files:
        mask_file = mask_dir / img_file.name

        if not mask_file.exists():
            continue

        image = cv2.imread(str(img_file))
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            continue

        mask_bool = mask > 127
        mask_3ch = np.stack([mask_bool.astype(np.uint8) * 255] * 3, axis=-1)
        original_condition = (image.astype(np.float32) * (mask_3ch / 255)).astype(np.uint8)

        print(f"\nProcessing {img_file.name}:")

        for aug_name, config in aug_configs.items():
            aug = MaskAugmentation(config)

            # 创建多次增强的结果
            results = []
            for i in range(3):
                augmented_mask = aug(mask_bool.copy())
                aug_mask_3ch = np.stack([augmented_mask.astype(np.uint8) * 255] * 3, axis=-1)
                augmented_condition = (image.astype(np.float32) * (aug_mask_3ch / 255)).astype(np.uint8)

                comparison = create_comparison_image(
                    image, mask, augmented_mask.astype(np.uint8) * 255,
                    original_condition, augmented_condition,
                    title=aug_name
                )
                results.append(comparison)

                # 统计变化
                diff_pixels = np.sum(mask_bool != augmented_mask)
                diff_ratio = diff_pixels / mask_bool.size * 100
                print(f"  {aug_name} #{i+1}: {diff_pixels} pixels ({diff_ratio:.2f}%)")

            # 保存结果
            for i, result in enumerate(results):
                save_path = output_path / f"{img_file.stem}_{aug_name}_{i+1}.png"
                cv2.imwrite(str(save_path), result)

    print(f"\nIndividual augmentation results saved to {output_path}")


def test_combined_augmentations(
    data_dir: str,
    output_dir: str = "test_outputs",
    num_samples: int = 3,
    num_augmentations: int = 5,
):
    """
    测试组合的mask增强效果
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir) / "combined"
    output_path.mkdir(parents=True, exist_ok=True)

    image_dir = data_path / "image"
    mask_dir = data_path / "mask"

    # 不同强度的配置
    configs = {
        "light": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.3, "noise_std": 1.0, "edge_width": 3},
            "morphology": {"prob": 0.3, "kernel_range": [1, 3]},
            "blur_threshold": {"prob": 0.2, "kernel_range": [3, 7], "threshold_range": [0.4, 0.6]},
            "contour_jitter": {"prob": 0.2, "noise_std": 1.5},
            "elastic_deform": {"prob": 0.2, "alpha": 8.0, "sigma": 3.0},
        }),
        "medium": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.5, "noise_std": 2.0, "edge_width": 5},
            "morphology": {"prob": 0.5, "kernel_range": [1, 5]},
            "blur_threshold": {"prob": 0.3, "kernel_range": [3, 9], "threshold_range": [0.3, 0.7]},
            "contour_jitter": {"prob": 0.3, "noise_std": 2.5},
            "elastic_deform": {"prob": 0.3, "alpha": 12.0, "sigma": 4.0},
        }),
        "strong": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.7, "noise_std": 3.0, "edge_width": 7},
            "morphology": {"prob": 0.7, "kernel_range": [3, 7]},
            "blur_threshold": {"prob": 0.5, "kernel_range": [5, 11], "threshold_range": [0.25, 0.75]},
            "contour_jitter": {"prob": 0.5, "noise_std": 4.0},
            "elastic_deform": {"prob": 0.5, "alpha": 18.0, "sigma": 5.0},
        }),
    }

    image_files = sorted(list(image_dir.glob("*.png")))[:num_samples]

    print(f"\nTesting combined augmentations on {len(image_files)} samples")
    print(f"Output directory: {output_path}")

    for img_file in image_files:
        mask_file = mask_dir / img_file.name

        if not mask_file.exists():
            continue

        image = cv2.imread(str(img_file))
        mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)

        if image is None or mask is None:
            continue

        mask_bool = mask > 127
        mask_3ch = np.stack([mask_bool.astype(np.uint8) * 255] * 3, axis=-1)
        original_condition = (image.astype(np.float32) * (mask_3ch / 255)).astype(np.uint8)

        print(f"\nProcessing {img_file.name}:")

        for config_name, config in configs.items():
            aug = MaskAugmentation(config)

            for i in range(num_augmentations):
                augmented_mask = aug(mask_bool.copy())
                aug_mask_3ch = np.stack([augmented_mask.astype(np.uint8) * 255] * 3, axis=-1)
                augmented_condition = (image.astype(np.float32) * (aug_mask_3ch / 255)).astype(np.uint8)

                comparison = create_comparison_image(
                    image, mask, augmented_mask.astype(np.uint8) * 255,
                    original_condition, augmented_condition,
                    title=config_name
                )

                save_path = output_path / f"{img_file.stem}_{config_name}_{i+1}.png"
                cv2.imwrite(str(save_path), comparison)

                diff_pixels = np.sum(mask_bool != augmented_mask)
                diff_ratio = diff_pixels / mask_bool.size * 100
                print(f"  {config_name} #{i+1}: {diff_pixels} pixels ({diff_ratio:.2f}%)")

    print(f"\nCombined augmentation results saved to {output_path}")


def create_grid_comparison(
    data_dir: str,
    output_dir: str = "test_outputs",
):
    """
    创建一个网格对比图，展示所有增强方法的效果
    """
    data_path = Path(data_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    image_dir = data_path / "image"
    mask_dir = data_path / "mask"

    # 获取第一张图像
    image_files = sorted(list(image_dir.glob("*.png")))
    if not image_files:
        print("No images found")
        return

    img_file = image_files[0]
    mask_file = mask_dir / img_file.name

    image = cv2.imread(str(img_file))
    mask = cv2.imread(str(mask_file), cv2.IMREAD_GRAYSCALE)

    if image is None or mask is None:
        print("Failed to load image/mask")
        return

    # Resize for grid
    scale = 0.5
    image = cv2.resize(image, None, fx=scale, fy=scale)
    mask = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    mask_bool = mask > 127
    h, w = image.shape[:2]

    # 增强方法配置
    aug_methods = {
        "Original": None,
        "Edge Perturbation": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 1.0, "noise_std": 2.0, "edge_width": 5},
            "morphology": {"prob": 0.0},
            "blur_threshold": {"prob": 0.0},
            "contour_jitter": {"prob": 0.0},
            "elastic_deform": {"prob": 0.0},
        }),
        "Morphology": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.0},
            "morphology": {"prob": 1.0, "kernel_range": [3, 5]},
            "blur_threshold": {"prob": 0.0},
            "contour_jitter": {"prob": 0.0},
            "elastic_deform": {"prob": 0.0},
        }),
        "Blur+Threshold": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.0},
            "morphology": {"prob": 0.0},
            "blur_threshold": {"prob": 1.0, "kernel_range": [7, 11], "threshold_range": [0.35, 0.65]},
            "contour_jitter": {"prob": 0.0},
            "elastic_deform": {"prob": 0.0},
        }),
        "Contour Jitter": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.0},
            "morphology": {"prob": 0.0},
            "blur_threshold": {"prob": 0.0},
            "contour_jitter": {"prob": 1.0, "noise_std": 3.0},
            "elastic_deform": {"prob": 0.0},
        }),
        "Elastic Deform": OmegaConf.create({
            "enabled": True,
            "edge_perturbation": {"prob": 0.0},
            "morphology": {"prob": 0.0},
            "blur_threshold": {"prob": 0.0},
            "contour_jitter": {"prob": 0.0},
            "elastic_deform": {"prob": 1.0, "alpha": 15.0, "sigma": 4.0},
        }),
    }

    # 创建网格
    cells = []
    for name, config in aug_methods.items():
        if config is None:
            aug_mask = mask_bool
        else:
            aug = MaskAugmentation(config)
            aug_mask = aug(mask_bool.copy())

        # 创建可视化
        mask_vis = np.zeros((h, w, 3), dtype=np.uint8)
        mask_vis[aug_mask] = [255, 255, 255]

        # 在原图上叠加mask边缘
        overlay = image.copy()
        edges = cv2.Canny(aug_mask.astype(np.uint8) * 255, 50, 150)
        overlay[edges > 0] = [0, 255, 0]

        # 计算condition
        mask_3ch = np.stack([aug_mask.astype(np.uint8)] * 3, axis=-1)
        condition = (image.astype(np.float32) * mask_3ch).astype(np.uint8)

        # 组合: mask, overlay, condition
        cell = np.hstack([mask_vis, overlay, condition])

        # 添加标题
        cv2.putText(cell, name, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

        cells.append(cell)

    # 2行3列布局
    row1 = np.hstack(cells[:3])
    row2 = np.hstack(cells[3:])
    grid = np.vstack([row1, row2])

    save_path = output_path / "augmentation_grid.png"
    cv2.imwrite(str(save_path), grid)
    print(f"\nGrid comparison saved to {save_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test augmentation visualization")
    parser.add_argument("--data-dir", type=str,
                       default="/mnt/pfs/datasets/dit/251225-charge-sim",
                       help="Dataset directory")
    parser.add_argument("--output-dir", type=str, default="test_outputs",
                       help="Output directory")
    parser.add_argument("--num-samples", type=int, default=3,
                       help="Number of samples to test")

    args = parser.parse_args()

    # 测试单独的增强方法
    test_individual_augmentations(
        args.data_dir,
        args.output_dir,
        args.num_samples,
    )

    # 测试组合增强效果
    test_combined_augmentations(
        args.data_dir,
        args.output_dir,
        args.num_samples,
        num_augmentations=3,
    )

    # 创建网格对比图
    create_grid_comparison(
        args.data_dir,
        args.output_dir,
    )

    print("\nDone!")
