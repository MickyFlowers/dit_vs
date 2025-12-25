"""
LMDB Storage for fast data loading.
Stores image and mask pairs efficiently.

数据格式:
- image: 目标图像 (H, W, 3), BGR, uint8
- mask: 布尔掩码 (H, W), bool 或 uint8
  - True/255: 需要保留的区域
  - False/0: 需要生成的区域
"""

import os
import pickle
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import lmdb
import numpy as np
from tqdm import tqdm


class LMDBStorage:
    """
    LMDB-based storage for image-mask pairs.

    存储格式:
    - image: 目标完整图像
    - mask: 布尔掩码，True表示可见区域

    使用时:
    - condition = image * mask (可见部分)
    - target = image (完整图像)
    """

    def __init__(
        self,
        lmdb_path: str,
        readonly: bool = True,
        map_size: int = 1024 ** 4,  # 1TB default
    ):
        self.lmdb_path = Path(lmdb_path)
        self.readonly = readonly
        self.map_size = map_size
        self.env = None
        self._length = None

    def open(self):
        """Open the LMDB environment."""
        if self.env is not None:
            return

        self.lmdb_path.parent.mkdir(parents=True, exist_ok=True)

        self.env = lmdb.open(
            str(self.lmdb_path),
            map_size=self.map_size,
            readonly=self.readonly,
            lock=not self.readonly,
            readahead=False,
            meminit=False,
        )

        with self.env.begin() as txn:
            length_bytes = txn.get(b"__length__")
            self._length = int(length_bytes.decode()) if length_bytes else 0

    def close(self):
        """Close the LMDB environment."""
        if self.env is not None:
            self.env.close()
            self.env = None

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    def __len__(self) -> int:
        if self.env is None:
            self.open()
        return self._length

    def __getitem__(self, idx: int) -> Dict[str, np.ndarray]:
        if self.env is None:
            self.open()

        with self.env.begin() as txn:
            data_bytes = txn.get(f"sample_{idx}".encode())
            if data_bytes is None:
                raise IndexError(f"Sample {idx} not found")
            data = pickle.loads(data_bytes)

        return data

    @classmethod
    def create_from_cv2_images(
        cls,
        lmdb_path: str,
        image_mask_pairs: List[Tuple[np.ndarray, np.ndarray]],
        compress: bool = True,
        compression_quality: int = 95,
    ) -> "LMDBStorage":
        """
        Create LMDB database from list of (image, mask) pairs.

        Args:
            lmdb_path: Path to create LMDB database
            image_mask_pairs: List of (image, mask) tuples
                - image: (H, W, 3), BGR, uint8
                - mask: (H, W), bool or uint8 (非零为True)
            compress: Whether to compress images
            compression_quality: JPEG quality

        Returns:
            LMDBStorage instance (readonly)
        """
        lmdb_path = Path(lmdb_path)
        lmdb_path.parent.mkdir(parents=True, exist_ok=True)

        if len(image_mask_pairs) > 0:
            sample_img, sample_mask = image_mask_pairs[0]
            sample_size = sample_img.nbytes + sample_mask.nbytes
            map_size = sample_size * len(image_mask_pairs) * 2
        else:
            map_size = 1024 ** 3

        env = lmdb.open(
            str(lmdb_path),
            map_size=map_size,
            readonly=False,
            lock=True,
            readahead=False,
            meminit=False,
        )

        with env.begin(write=True) as txn:
            for idx, (image, mask) in enumerate(tqdm(
                image_mask_pairs, desc="Writing to LMDB"
            )):
                # 确保mask是bool或uint8
                if mask.dtype == bool:
                    mask_uint8 = mask.astype(np.uint8) * 255
                else:
                    mask_uint8 = (mask > 0).astype(np.uint8) * 255

                if compress:
                    _, img_encoded = cv2.imencode(
                        '.jpg', image,
                        [cv2.IMWRITE_JPEG_QUALITY, compression_quality]
                    )
                    # PNG for lossless mask compression
                    _, mask_encoded = cv2.imencode('.png', mask_uint8)

                    data = {
                        'image': img_encoded,
                        'mask': mask_encoded,
                        'compressed': True,
                    }
                else:
                    data = {
                        'image': image,
                        'mask': mask_uint8,
                        'compressed': False,
                    }

                txn.put(
                    f"sample_{idx}".encode(),
                    pickle.dumps(data)
                )

            txn.put(b"__length__", str(len(image_mask_pairs)).encode())

        env.close()

        return cls(str(lmdb_path), readonly=True)

    @classmethod
    def create_from_directories(
        cls,
        lmdb_path: str,
        image_dir: str,
        mask_dir: str,
        image_ext: str = ".png",
        mask_ext: str = ".png",
        compress: bool = True,
        compression_quality: int = 95,
    ) -> "LMDBStorage":
        """
        Create LMDB database from image and mask directories.

        Args:
            lmdb_path: Path to create LMDB database
            image_dir: Directory containing target images
            mask_dir: Directory containing masks (grayscale, 非零=True)
            image_ext: Image file extension
            mask_ext: Mask file extension
            compress: Whether to compress
            compression_quality: JPEG quality

        Returns:
            LMDBStorage instance (readonly)
        """
        image_dir = Path(image_dir)
        mask_dir = Path(mask_dir)

        image_files = sorted(image_dir.glob(f"*{image_ext}"))

        pairs = []
        for img_path in tqdm(image_files, desc="Loading images"):
            mask_path = mask_dir / f"{img_path.stem}{mask_ext}"
            if not mask_path.exists():
                print(f"Warning: No mask for {img_path.name}, skipping")
                continue

            image = cv2.imread(str(img_path))
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

            if image is None or mask is None:
                print(f"Warning: Failed to load {img_path.name}, skipping")
                continue

            pairs.append((image, mask))

        return cls.create_from_cv2_images(
            lmdb_path, pairs, compress, compression_quality
        )

    def get_sample(self, idx: int) -> Dict[str, np.ndarray]:
        """
        Get a decoded sample by index.

        Returns:
            Dictionary with:
            - 'image': (H, W, 3), BGR, uint8
            - 'mask': (H, W), bool
        """
        data = self[idx]

        if data.get('compressed', False):
            image = cv2.imdecode(data['image'], cv2.IMREAD_COLOR)
            mask = cv2.imdecode(data['mask'], cv2.IMREAD_GRAYSCALE)
        else:
            image = data['image']
            mask = data['mask']

        # 转换为bool
        mask_bool = mask > 127

        return {
            'image': image,
            'mask': mask_bool,
        }

    def add_sample(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        compress: bool = True,
        compression_quality: int = 95,
    ) -> int:
        """
        Add a single sample to the database.

        Args:
            image: Target image (H, W, 3), BGR, uint8
            mask: Mask (H, W), bool or uint8 (非零为True)
            compress: Whether to compress
            compression_quality: JPEG quality

        Returns:
            Index of the added sample
        """
        if self.readonly:
            raise RuntimeError("Cannot add samples in readonly mode")

        if self.env is None:
            self.open()

        idx = self._length

        # 转换mask
        if mask.dtype == bool:
            mask_uint8 = mask.astype(np.uint8) * 255
        else:
            mask_uint8 = (mask > 0).astype(np.uint8) * 255

        with self.env.begin(write=True) as txn:
            if compress:
                _, img_encoded = cv2.imencode(
                    '.jpg', image,
                    [cv2.IMWRITE_JPEG_QUALITY, compression_quality]
                )
                _, mask_encoded = cv2.imencode('.png', mask_uint8)

                data = {
                    'image': img_encoded,
                    'mask': mask_encoded,
                    'compressed': True,
                }
            else:
                data = {
                    'image': image,
                    'mask': mask_uint8,
                    'compressed': False,
                }

            txn.put(
                f"sample_{idx}".encode(),
                pickle.dumps(data)
            )

            self._length += 1
            txn.put(b"__length__", str(self._length).encode())

        return idx


def save_cv2_to_lmdb(
    lmdb_path: str,
    images: List[np.ndarray],
    masks: List[np.ndarray],
    compress: bool = True,
) -> LMDBStorage:
    """
    Convenience function to save cv2 images and masks to LMDB.

    Args:
        lmdb_path: Path for LMDB database
        images: List of target images (BGR, uint8)
        masks: List of masks (bool or uint8, 非零为True)
        compress: Whether to compress images

    Returns:
        LMDBStorage instance
    """
    pairs = list(zip(images, masks))
    return LMDBStorage.create_from_cv2_images(lmdb_path, pairs, compress)
