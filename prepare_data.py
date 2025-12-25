#!/usr/bin/env python3
"""
Data preparation script for Seg2Img model.

This script helps prepare training data in various formats:
1. From directories of images and masks
2. From cv2 images captured from camera
3. Convert to LMDB for faster training

数据格式:
- image: 目标完整图像 (H, W, 3), BGR, uint8
- mask: 掩码 (H, W), 白色(255)=可见区域, 黑色(0)=需要生成

Usage:
    # From directories
    python prepare_data.py from-dirs \
        --image-dir data/images \
        --mask-dir data/masks \
        --output data/lmdb

    # Verify LMDB
    python prepare_data.py verify --lmdb-path data/lmdb

    # Show sample
    python prepare_data.py show --lmdb-path data/lmdb --index 0
"""

import argparse
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import cv2
import numpy as np

from src.data.lmdb_storage import LMDBStorage, save_cv2_to_lmdb


def from_directories(args):
    """Create LMDB from image and mask directories."""
    print(f"Creating LMDB from directories:")
    print(f"  Image dir: {args.image_dir}")
    print(f"  Mask dir: {args.mask_dir}")
    print(f"  Output: {args.output}")

    storage = LMDBStorage.create_from_directories(
        lmdb_path=args.output,
        image_dir=args.image_dir,
        mask_dir=args.mask_dir,
        image_ext=args.image_ext,
        mask_ext=args.mask_ext,
        compress=not args.no_compress,
        compression_quality=args.quality,
    )

    print(f"Created LMDB with {len(storage)} samples")


def verify_lmdb(args):
    """Verify LMDB integrity."""
    print(f"Verifying LMDB at {args.lmdb_path}...")

    storage = LMDBStorage(args.lmdb_path, readonly=True)
    storage.open()

    print(f"Total samples: {len(storage)}")

    # Check a few samples
    errors = 0
    for i in range(min(len(storage), 10)):
        try:
            sample = storage.get_sample(i)
            img = sample["image"]
            mask = sample["mask"]
            print(f"  Sample {i}: image {img.shape}, mask {mask.shape} (dtype={mask.dtype})")
        except Exception as e:
            print(f"  Sample {i}: ERROR - {e}")
            errors += 1

    if errors == 0:
        print("Verification passed!")
    else:
        print(f"Verification failed with {errors} errors")


def show_sample(args):
    """Show a sample from LMDB."""
    storage = LMDBStorage(args.lmdb_path, readonly=True)
    storage.open()

    if args.index >= len(storage):
        print(f"Index {args.index} out of range (max: {len(storage) - 1})")
        return

    sample = storage.get_sample(args.index)
    image = sample["image"]
    mask = sample["mask"]  # bool array

    # 生成 condition = image * mask
    mask_3ch = np.stack([mask] * 3, axis=-1)
    condition = image * mask_3ch

    print(f"Sample {args.index}:")
    print(f"  Image shape: {image.shape}")
    print(f"  Mask shape: {mask.shape} (dtype={mask.dtype})")
    print(f"  Visible pixels: {mask.sum()} / {mask.size} ({100*mask.sum()/mask.size:.1f}%)")

    if args.save:
        cv2.imwrite(f"sample_{args.index}_image.png", image)
        cv2.imwrite(f"sample_{args.index}_mask.png", mask.astype(np.uint8) * 255)
        cv2.imwrite(f"sample_{args.index}_condition.png", condition)
        print(f"  Saved to sample_{args.index}_*.png")
    else:
        # Display: condition | image
        combined = cv2.hconcat([condition, image])
        cv2.imshow(f"Sample {args.index} (Condition | Target)", combined)
        print("Press any key to close...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def from_camera_demo(args):
    """
    Demo: Capture and save data from camera.

    This is a template showing how to integrate with camera capture.
    In practice, you would integrate with your mask generation pipeline.
    """
    print("Camera capture demo")
    print("This demonstrates how to save cv2 images and masks to LMDB")
    print()

    # Example: Create synthetic data
    print("Creating synthetic demo data...")

    images = []
    masks = []

    for i in range(10):
        # Create random image
        image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)

        # Create random mask (bool, True=visible)
        mask = np.zeros((480, 640), dtype=bool)
        for _ in range(5):
            x, y = np.random.randint(0, 640), np.random.randint(0, 480)
            r = np.random.randint(30, 100)
            cv2.circle(mask.view(np.uint8), (x, y), r, 1, -1)

        images.append(image)
        masks.append(mask)

    # Save to LMDB
    output_path = args.output or "data/demo_lmdb"
    storage = save_cv2_to_lmdb(output_path, images, masks)

    print(f"Saved {len(storage)} samples to {output_path}")
    print()
    print("In your actual pipeline, replace the random data generation with:")
    print("  1. Capture frame from camera: frame = camera.read()")
    print("  2. Generate mask: mask = get_visible_mask(frame)  # bool, True=visible")
    print("  3. Append to lists: images.append(frame), masks.append(mask)")


def example_camera_integration():
    """
    Example code for camera integration (not run directly).

    This shows how to capture data from a camera and save to LMDB.
    """
    example_code = '''
# Example: Capturing data from camera with RealSense

import pyrealsense2 as rs
import cv2
import numpy as np
from src.data.lmdb_storage import LMDBStorage

# Initialize camera
pipeline = rs.pipeline()
config = rs.config()
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
pipeline.start(config)

# Initialize LMDB storage
storage = LMDBStorage("data/camera_lmdb", readonly=False, map_size=10 * 1024**3)
storage.open()

# Your mask generation function
# def get_visible_mask(image) -> np.ndarray:
#     # Returns bool mask where True = visible region
#     pass

try:
    frame_count = 0
    while frame_count < 10000:  # Capture 10000 frames
        # Get frame
        frames = pipeline.wait_for_frames()
        color_frame = frames.get_color_frame()
        if not color_frame:
            continue

        # Convert to numpy
        image = np.asanyarray(color_frame.get_data())

        # Generate mask (replace with your logic)
        # mask = get_visible_mask(image)  # bool, True=visible
        mask = np.ones((480, 640), dtype=bool)  # Placeholder: all visible

        # Save to LMDB
        storage.add_sample(image, mask, compress=True)

        frame_count += 1
        if frame_count % 100 == 0:
            print(f"Captured {frame_count} frames")

finally:
    pipeline.stop()
    storage.close()

print(f"Saved {frame_count} frames to LMDB")
'''
    print(example_code)


def main():
    parser = argparse.ArgumentParser(
        description="Prepare data for Seg2Img training"
    )

    subparsers = parser.add_subparsers(dest="command", help="Command to run")

    # From directories command
    dir_parser = subparsers.add_parser(
        "from-dirs",
        help="Create LMDB from image and mask directories"
    )
    dir_parser.add_argument(
        "--image-dir", "-i",
        required=True,
        help="Directory containing target images"
    )
    dir_parser.add_argument(
        "--mask-dir", "-m",
        required=True,
        help="Directory containing masks (grayscale, white=visible, black=generate)"
    )
    dir_parser.add_argument(
        "--output", "-o",
        required=True,
        help="Output LMDB path"
    )
    dir_parser.add_argument(
        "--image-ext",
        default=".png",
        help="Image file extension (default: .png)"
    )
    dir_parser.add_argument(
        "--mask-ext",
        default=".png",
        help="Mask file extension (default: .png)"
    )
    dir_parser.add_argument(
        "--no-compress",
        action="store_true",
        help="Don't compress images"
    )
    dir_parser.add_argument(
        "--quality",
        type=int,
        default=95,
        help="JPEG quality for compression (default: 95)"
    )

    # Verify command
    verify_parser = subparsers.add_parser(
        "verify",
        help="Verify LMDB integrity"
    )
    verify_parser.add_argument(
        "--lmdb-path", "-l",
        required=True,
        help="Path to LMDB directory"
    )

    # Show sample command
    show_parser = subparsers.add_parser(
        "show",
        help="Show a sample from LMDB"
    )
    show_parser.add_argument(
        "--lmdb-path", "-l",
        required=True,
        help="Path to LMDB directory"
    )
    show_parser.add_argument(
        "--index", "-i",
        type=int,
        default=0,
        help="Sample index to show"
    )
    show_parser.add_argument(
        "--save",
        action="store_true",
        help="Save sample to files instead of displaying"
    )

    # Camera demo command
    camera_parser = subparsers.add_parser(
        "camera-demo",
        help="Demo: Create synthetic data (shows camera integration pattern)"
    )
    camera_parser.add_argument(
        "--output", "-o",
        default=None,
        help="Output LMDB path"
    )

    # Camera example command
    example_parser = subparsers.add_parser(
        "camera-example",
        help="Show example code for camera integration"
    )

    args = parser.parse_args()

    if args.command == "from-dirs":
        from_directories(args)
    elif args.command == "verify":
        verify_lmdb(args)
    elif args.command == "show":
        show_sample(args)
    elif args.command == "camera-demo":
        from_camera_demo(args)
    elif args.command == "camera-example":
        example_camera_integration()
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
