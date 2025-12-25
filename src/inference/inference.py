"""
Inference module for mask-conditioned image generation.

支持两种模型类型:
1. 使用train_dit.py训练的模型 (推荐, 两阶段训练)
2. 使用旧版train.py训练的模型 (兼容)

输入:
- image: 部分可见的图像
- mask: 布尔掩码，True表示可见区域

生成:
- 完整图像，填补mask为False的区域
"""

from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch
from diffusers import DDIMScheduler
from tqdm import tqdm


class Seg2ImgInference:
    """
    推理类，用于从masked图像生成完整图像。

    支持:
    - 加载两阶段训练的模型 (VAE + DiT)
    - 预处理输入(图像+mask生成condition)
    - DDIM快速采样
    - 后处理和保存
    """

    def __init__(
        self,
        dit_checkpoint: str,
        vae_checkpoint: str,
        device: Optional[str] = None,
        use_ema: bool = True,
        num_inference_steps: int = 50,
    ):
        """
        Args:
            dit_checkpoint: DiT模型checkpoint路径
            vae_checkpoint: VAE模型checkpoint路径
            device: 推理设备
            use_ema: 是否使用EMA权重
            num_inference_steps: DDIM采样步数
        """
        self.dit_checkpoint_path = Path(dit_checkpoint)
        self.vae_checkpoint_path = Path(vae_checkpoint)
        self.num_inference_steps = num_inference_steps

        # Device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        # Load models
        self.vae, self.dit, self.config = self._load_models(use_ema)

        # Get image size
        self.target_height = self.config.get('image_height', 256)
        self.target_width = self.config.get('image_width', 320)

        # DDIM scheduler
        self.scheduler = DDIMScheduler(
            num_train_timesteps=self.config.get('num_train_timesteps', 1000),
            beta_schedule="scaled_linear",
            beta_start=0.00085,
            beta_end=0.012,
            prediction_type="epsilon",
        )

        print(f"Model loaded on {self.device}")
        print(f"  VAE downsample: {self.vae.downsample_factor}x")
        print(f"  Image size: {self.target_height}x{self.target_width}")

    def _load_models(self, use_ema: bool):
        """Load VAE and DiT models."""
        from ..models.vae import LightweightVAE
        from ..models.dit import DiT

        # Load VAE
        vae_ckpt = torch.load(self.vae_checkpoint_path, map_location='cpu')

        vae = LightweightVAE(
            in_channels=3,
            latent_channels=vae_ckpt.get('config', {}).get('latent_channels', 8),
            base_channels=64,
            channel_mult=(1, 2),
        )
        vae.load_state_dict(vae_ckpt['state_dict'])
        vae = vae.to(self.device)
        vae.eval()
        vae.requires_grad_(False)

        # Load DiT
        dit_ckpt = torch.load(self.dit_checkpoint_path, map_location='cpu')
        config = dit_ckpt.get('args', {})
        dit_config = dit_ckpt.get('dit_config', {})

        # Prefer dit_config (new format), fallback to args (old format)
        condition_type = dit_config.get('condition_type') or config.get('condition_type', 'cross_attention')

        dit = DiT(
            in_channels=vae.latent_channels,
            out_channels=vae.latent_channels,
            hidden_size=dit_config.get('hidden_size') or config.get('dit_hidden_size', 384),
            depth=dit_config.get('depth') or config.get('dit_depth', 12),
            num_heads=dit_config.get('num_heads') or config.get('dit_num_heads', 6),
            mlp_ratio=4.0,
            patch_size=dit_config.get('patch_size') or config.get('dit_patch_size', 2),
            condition_channels=vae.latent_channels,
            condition_type=condition_type,
        )
        print(f"  Condition type: {condition_type}")

        # Load weights (EMA or regular)
        if use_ema and 'ema_state_dict' in dit_ckpt:
            ema_state = dit_ckpt['ema_state_dict']
            dit.load_state_dict(dit_ckpt['dit_state_dict'])
            # Apply EMA shadow weights
            for name, param in dit.named_parameters():
                if name in ema_state.get('shadow', {}):
                    param.data.copy_(ema_state['shadow'][name])
            print("Using EMA weights")
        else:
            dit.load_state_dict(dit_ckpt['dit_state_dict'])

        dit = dit.to(self.device)
        dit.eval()
        dit.requires_grad_(False)

        return vae, dit, config

    def preprocess(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        resize: bool = True,
    ) -> torch.Tensor:
        """
        预处理图像和mask，生成condition。

        Args:
            image: 图像 (HWC, uint8, BGR)
            mask: 掩码 (HW, bool or uint8), True=可见区域
            resize: 是否resize到目标尺寸

        Returns:
            condition张量 (1, C, H, W), 范围 [-1, 1]
            (image * mask, 可见部分)
        """
        img = image.copy()

        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Convert mask to bool if needed
        if mask.dtype != bool:
            mask = mask > 127

        if resize:
            img = cv2.resize(
                img, (self.target_width, self.target_height),
                interpolation=cv2.INTER_LINEAR
            )
            mask = cv2.resize(
                mask.astype(np.uint8), (self.target_width, self.target_height),
                interpolation=cv2.INTER_NEAREST
            ) > 0

        # BGR to RGB
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        # Generate condition: image * mask
        mask_3ch = np.stack([mask] * 3, axis=-1)
        condition = img * mask_3ch

        # To tensor, normalize
        condition = torch.from_numpy(condition).float().permute(2, 0, 1)
        condition = (condition / 127.5) - 1.0

        return condition.unsqueeze(0).to(self.device)

    def preprocess_condition(
        self,
        condition: np.ndarray,
        resize: bool = True,
    ) -> torch.Tensor:
        """
        直接预处理已生成的condition图像。

        Args:
            condition: 已mask的图像 (HWC, uint8, BGR)
            resize: 是否resize到目标尺寸

        Returns:
            condition张量 (1, C, H, W), 范围 [-1, 1]
        """
        cond = condition.copy()

        if len(cond.shape) == 2:
            cond = cv2.cvtColor(cond, cv2.COLOR_GRAY2BGR)

        if resize:
            cond = cv2.resize(
                cond, (self.target_width, self.target_height),
                interpolation=cv2.INTER_LINEAR
            )

        # BGR to RGB
        cond = cv2.cvtColor(cond, cv2.COLOR_BGR2RGB)

        # To tensor, normalize
        cond = torch.from_numpy(cond).float().permute(2, 0, 1)
        cond = (cond / 127.5) - 1.0

        return cond.unsqueeze(0).to(self.device)

    def postprocess(self, image: torch.Tensor) -> np.ndarray:
        """
        后处理生成的图像。

        Args:
            image: 图像张量 (B, C, H, W), 范围 [-1, 1]

        Returns:
            numpy数组 (H, W, C), uint8, BGR
        """
        image = ((image + 1) / 2).clamp(0, 1)
        image = image[0].permute(1, 2, 0).cpu().numpy()
        image = (image * 255).astype(np.uint8)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
        return image

    @torch.no_grad()
    def generate(
        self,
        image: Union[np.ndarray, str, Path],
        mask: Union[np.ndarray, str, Path],
        num_inference_steps: Optional[int] = None,
        seed: Optional[int] = None,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        从image和mask生成完整图像。

        Args:
            image: 输入图像 (numpy数组或路径)
            mask: 掩码 (numpy数组或路径), True/非零=可见区域
            num_inference_steps: 采样步数
            seed: 随机种子
            output_size: 输出尺寸 (height, width)

        Returns:
            生成的完整图像 (HWC, uint8, BGR)
        """
        if num_inference_steps is None:
            num_inference_steps = self.num_inference_steps

        # Load if path
        if isinstance(image, (str, Path)):
            image = cv2.imread(str(image))
            if image is None:
                raise ValueError(f"Could not load image: {image}")

        if isinstance(mask, (str, Path)):
            mask = cv2.imread(str(mask), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise ValueError(f"Could not load mask: {mask}")

        # Preprocess
        cond_tensor = self.preprocess(image, mask)

        # Encode condition
        cond_latent = self.vae.encode(cond_tensor, sample=False)

        # Get latent size
        latent_h, latent_w = self.vae.get_latent_size(
            (self.target_height, self.target_width)
        )

        # Initialize noise
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None

        latent = torch.randn(
            1, self.vae.latent_channels, latent_h, latent_w,
            device=self.device, generator=generator
        )

        # DDIM sampling
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)

        for t in tqdm(self.scheduler.timesteps, desc="Sampling", leave=False):
            timestep = t.expand(1)
            noise_pred = self.dit(latent, timestep, cond_latent)
            latent = self.scheduler.step(noise_pred, t, latent).prev_sample

        # Decode
        generated = self.vae.decode(latent)

        # Postprocess
        result = self.postprocess(generated)

        if output_size is not None:
            result = cv2.resize(result, (output_size[1], output_size[0]))

        return result

    @torch.no_grad()
    def generate_from_condition(
        self,
        condition: Union[np.ndarray, str, Path],
        num_inference_steps: Optional[int] = None,
        seed: Optional[int] = None,
        output_size: Optional[Tuple[int, int]] = None,
    ) -> np.ndarray:
        """
        从已生成的condition图像生成完整图像。

        Args:
            condition: 已mask的图像 (numpy数组或路径)
            num_inference_steps: 采样步数
            seed: 随机种子
            output_size: 输出尺寸 (height, width)

        Returns:
            生成的完整图像 (HWC, uint8, BGR)
        """
        if num_inference_steps is None:
            num_inference_steps = self.num_inference_steps

        # Load if path
        if isinstance(condition, (str, Path)):
            condition = cv2.imread(str(condition))
            if condition is None:
                raise ValueError(f"Could not load condition: {condition}")

        # Preprocess
        cond_tensor = self.preprocess_condition(condition)

        # Encode condition
        cond_latent = self.vae.encode(cond_tensor, sample=False)

        # Get latent size
        latent_h, latent_w = self.vae.get_latent_size(
            (self.target_height, self.target_width)
        )

        # Initialize noise
        if seed is not None:
            generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            generator = None

        latent = torch.randn(
            1, self.vae.latent_channels, latent_h, latent_w,
            device=self.device, generator=generator
        )

        # DDIM sampling
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)

        for t in tqdm(self.scheduler.timesteps, desc="Sampling", leave=False):
            timestep = t.expand(1)
            noise_pred = self.dit(latent, timestep, cond_latent)
            latent = self.scheduler.step(noise_pred, t, latent).prev_sample

        # Decode
        generated = self.vae.decode(latent)

        # Postprocess
        result = self.postprocess(generated)

        if output_size is not None:
            result = cv2.resize(result, (output_size[1], output_size[0]))

        return result

    @torch.no_grad()
    def generate_batch(
        self,
        conditions: List[Union[np.ndarray, str, Path]],
        num_inference_steps: Optional[int] = None,
        seed: Optional[int] = None,
        batch_size: int = 4,
    ) -> List[np.ndarray]:
        """
        批量生成图像。

        Args:
            conditions: condition图像列表 (已经是image*mask的结果)
            num_inference_steps: 采样步数
            seed: 随机种子
            batch_size: 批大小

        Returns:
            生成的图像列表
        """
        results = []

        for i in tqdm(range(0, len(conditions), batch_size), desc="Generating"):
            batch = conditions[i:i + batch_size]

            tensors = []
            for cond in batch:
                if isinstance(cond, (str, Path)):
                    cond = cv2.imread(str(cond))
                tensors.append(self.preprocess_condition(cond))

            cond_batch = torch.cat(tensors, dim=0)
            B = cond_batch.shape[0]

            # Encode condition
            cond_latent = self.vae.encode(cond_batch, sample=False)

            latent_h, latent_w = self.vae.get_latent_size(
                (self.target_height, self.target_width)
            )

            if seed is not None:
                generator = torch.Generator(device=self.device).manual_seed(seed + i)
            else:
                generator = None

            latent = torch.randn(
                B, self.vae.latent_channels, latent_h, latent_w,
                device=self.device, generator=generator
            )

            self.scheduler.set_timesteps(
                num_inference_steps or self.num_inference_steps,
                device=self.device
            )

            for t in self.scheduler.timesteps:
                timestep = t.expand(B)
                noise_pred = self.dit(latent, timestep, cond_latent)
                latent = self.scheduler.step(noise_pred, t, latent).prev_sample

            generated = self.vae.decode(latent)

            for j in range(B):
                image = self.postprocess(generated[j:j+1])
                results.append(image)

        return results

    def save_result(self, image: np.ndarray, output_path: Union[str, Path]):
        """保存生成的图像。"""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)


def main():
    """CLI入口。"""
    import argparse

    parser = argparse.ArgumentParser(description="Generate images from masked condition")

    parser.add_argument("--dit-checkpoint", "-d", required=True,
                        help="Path to DiT checkpoint")
    parser.add_argument("--vae-checkpoint", "-v", required=True,
                        help="Path to VAE checkpoint")
    parser.add_argument("--image", "-i", required=True,
                        help="Input image")
    parser.add_argument("--mask", "-m", required=True,
                        help="Input mask (white=visible, black=to generate)")
    parser.add_argument("--output", "-o", required=True,
                        help="Output image path")
    parser.add_argument("--steps", "-s", type=int, default=50,
                        help="Inference steps")
    parser.add_argument("--seed", type=int, default=None,
                        help="Random seed")
    parser.add_argument("--device", type=str, default=None,
                        help="Device")

    args = parser.parse_args()

    inference = Seg2ImgInference(
        dit_checkpoint=args.dit_checkpoint,
        vae_checkpoint=args.vae_checkpoint,
        device=args.device,
        num_inference_steps=args.steps,
    )

    result = inference.generate(args.image, args.mask, seed=args.seed)
    inference.save_result(result, args.output)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
