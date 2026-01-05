"""
VAE models for encoding/decoding images to/from latent space.

提供多种VAE选项:
1. VAEWrapper: 预训练SD VAE (8x压缩, 冻结)
2. LightweightVAE: 自定义4x VAE (推荐用于单场景过拟合)

对于单场景过拟合，推荐使用 LightweightVAE:
- 4x压缩 vs 8x: 保留4倍更多空间信息
- 从头训练: 专门优化你的场景
- 噪声鲁棒: 训练时添加latent噪声，提高对DiT输出的容忍度
"""

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL


class VAEWrapper(nn.Module):
    """
    Wrapper around pretrained VAE for image encoding/decoding.

    Provides interface for:
    - Encoding images to latent space
    - Decoding latents back to images
    - Handling normalization
    """

    def __init__(
        self,
        pretrained_path: str = "stabilityai/sd-vae-ft-mse",
        scale_factor: float = 0.18215,
        device: Optional[torch.device] = None,
    ):
        """
        Args:
            pretrained_path: HuggingFace model path or local path
            scale_factor: Scaling factor for latents (SD uses 0.18215)
            device: Device to load model on
        """
        super().__init__()

        self.scale_factor = scale_factor

        # Load pretrained VAE
        self.vae = AutoencoderKL.from_pretrained(pretrained_path)

        # Freeze VAE parameters
        self.vae.requires_grad_(False)
        self.vae.eval()

        if device is not None:
            self.vae = self.vae.to(device)

    @property
    def latent_channels(self) -> int:
        """Number of channels in latent space."""
        return self.vae.config.latent_channels

    @property
    def downsample_factor(self) -> int:
        """Spatial downsampling factor."""
        return 2 ** (len(self.vae.config.block_out_channels) - 1)

    def get_latent_size(self, image_size: Tuple[int, int]) -> Tuple[int, int]:
        """
        Get latent size for given image size.

        Args:
            image_size: (height, width)

        Returns:
            (latent_height, latent_width)
        """
        h, w = image_size
        return h // self.downsample_factor, w // self.downsample_factor

    @torch.no_grad()
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode images to latent space.

        Args:
            x: Image tensor (B, C, H, W), normalized to [-1, 1]

        Returns:
            Latent tensor (B, latent_channels, H//8, W//8)
        """
        # Encode
        posterior = self.vae.encode(x).latent_dist

        # Sample from posterior (use mean for deterministic encoding)
        latent = posterior.mean

        # Scale
        latent = latent * self.scale_factor

        return latent

    @torch.no_grad()
    def encode_sample(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode images to latent space with sampling.

        Args:
            x: Image tensor (B, C, H, W), normalized to [-1, 1]

        Returns:
            Latent tensor (B, latent_channels, H//8, W//8)
        """
        posterior = self.vae.encode(x).latent_dist
        latent = posterior.sample()
        latent = latent * self.scale_factor
        return latent

    @torch.no_grad()
    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latents to images.

        Args:
            z: Latent tensor (B, latent_channels, H, W)

        Returns:
            Image tensor (B, C, H*8, W*8), normalized to [-1, 1]
        """
        # Unscale
        z = z / self.scale_factor

        # Decode
        x = self.vae.decode(z).sample

        return x

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode and decode (for testing).

        Args:
            x: Image tensor

        Returns:
            Tuple of (latent, reconstructed_image)
        """
        z = self.encode(x)
        x_recon = self.decode(z)
        return z, x_recon


class SegmentationEncoder(nn.Module):
    """
    Encoder for segmentation masks.

    Can use either:
    - The same pretrained VAE as images
    - A lightweight convolutional encoder
    """

    def __init__(
        self,
        mode: str = "vae",
        vae_wrapper: Optional[VAEWrapper] = None,
        channels: Tuple[int, ...] = (64, 128, 256, 4),
        in_channels: int = 3,
    ):
        """
        Args:
            mode: 'vae' to use pretrained VAE, 'conv' for custom encoder
            vae_wrapper: VAEWrapper instance (required if mode='vae')
            channels: Channel progression for conv encoder
            in_channels: Input channels
        """
        super().__init__()

        self.mode = mode

        if mode == "vae":
            if vae_wrapper is None:
                raise ValueError("vae_wrapper required when mode='vae'")
            self.vae = vae_wrapper
            self.encoder = None
        else:
            self.vae = None
            # Build convolutional encoder
            layers = []
            prev_ch = in_channels

            for i, ch in enumerate(channels):
                layers.extend([
                    nn.Conv2d(prev_ch, ch, 4, stride=2, padding=1),
                    nn.GroupNorm(min(32, ch), ch),
                    nn.SiLU() if i < len(channels) - 1 else nn.Identity(),
                ])
                prev_ch = ch

            self.encoder = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode segmentation mask.

        Args:
            x: Segmentation tensor (B, C, H, W), normalized to [-1, 1]

        Returns:
            Encoded tensor (B, latent_ch, H', W')
        """
        if self.mode == "vae":
            return self.vae.encode(x)
        else:
            return self.encoder(x)

    @property
    def out_channels(self) -> int:
        """Output channels."""
        if self.mode == "vae":
            return self.vae.latent_channels
        else:
            return self.encoder[-3].out_channels  # Last conv before norm


# =============================================================================
# Building Blocks for LightweightVAE
# =============================================================================

class ResBlock(nn.Module):
    """Residual block with GroupNorm and SiLU."""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.GroupNorm(min(32, in_ch), in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(min(32, out_ch), out_ch),
            nn.SiLU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.skip(x) + self.conv(x)


class AttnBlock(nn.Module):
    """Self-attention block for VAE."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm = nn.GroupNorm(32, channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj = nn.Conv2d(channels, channels, 1)
        self.scale = channels ** -0.5

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)

        q = self.q(h).reshape(B, C, -1)
        k = self.k(h).reshape(B, C, -1)
        v = self.v(h).reshape(B, C, -1)

        attn = torch.bmm(q.transpose(1, 2), k) * self.scale
        attn = attn.softmax(dim=-1)

        out = torch.bmm(v, attn.transpose(1, 2)).reshape(B, C, H, W)
        return x + self.proj(out)


class Downsample(nn.Module):
    """2x spatial downsampling."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class Upsample(nn.Module):
    """2x spatial upsampling."""

    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode='nearest')
        return self.conv(x)


# =============================================================================
# LightweightVAE - 推荐用于单场景过拟合
# =============================================================================

class LightweightVAE(nn.Module):
    """
    轻量级自定义VAE，专为单场景过拟合优化。

    相比预训练SD VAE的优势:
    - 4x压缩 (vs 8x): 480x640 → 120x160，保留4倍更多空间信息
    - 8通道latent (vs 4): 更大容量存储场景细节
    - 从头训练: 完全适应你的特定场景
    - 噪声鲁棒训练: latent添加噪声后仍能良好重建

    训练技巧:
    - 使用 latent_noise_std > 0 训练，使VAE对噪声latent鲁棒
    - 这样DiT生成的"不完美"latent也能被正确解码
    """

    def __init__(
        self,
        in_channels: int = 3,
        latent_channels: int = 8,
        base_channels: int = 64,
        channel_mult: Tuple[int, ...] = (1, 2, 4),  # 3层 = 2^3 = 8x? 不对，是4x
        num_res_blocks: int = 2,
        use_attention: bool = True,
        attention_levels: Tuple[int, ...] = (2,),  # 在哪些层使用attention
    ):
        """
        Args:
            in_channels: 输入图像通道数
            latent_channels: 潜空间通道数 (推荐8)
            base_channels: 基础通道数
            channel_mult: 每层的通道倍数，长度决定下采样次数
                         (1,2,4) = 3次下采样 = 8x压缩
                         (1,2) = 2次下采样 = 4x压缩 ← 推荐
            num_res_blocks: 每层残差块数量
            use_attention: 是否使用self-attention
            attention_levels: 在哪些层级使用attention (0-indexed)
        """
        super().__init__()

        self._latent_channels = latent_channels
        self._downsample_factor = 2 ** len(channel_mult)

        # ===================== Encoder =====================
        self.encoder_conv_in = nn.Conv2d(in_channels, base_channels, 3, padding=1)

        self.encoder_down = nn.ModuleList()
        ch = base_channels
        for i, mult in enumerate(channel_mult):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()

            for _ in range(num_res_blocks):
                blocks.append(ResBlock(ch, out_ch))
                ch = out_ch

            if use_attention and i in attention_levels:
                blocks.append(AttnBlock(ch))

            down = Downsample(ch) if i < len(channel_mult) - 1 else nn.Identity()

            self.encoder_down.append(nn.ModuleDict({
                'blocks': blocks,
                'downsample': down,
            }))

        # Encoder middle
        self.encoder_mid = nn.Sequential(
            ResBlock(ch, ch),
            AttnBlock(ch) if use_attention else nn.Identity(),
            ResBlock(ch, ch),
        )

        # Encoder output: mean and logvar
        self.encoder_conv_out = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.Conv2d(ch, latent_channels * 2, 3, padding=1),
        )

        # ===================== Decoder =====================
        self.decoder_conv_in = nn.Conv2d(latent_channels, ch, 3, padding=1)

        # Decoder middle
        self.decoder_mid = nn.Sequential(
            ResBlock(ch, ch),
            AttnBlock(ch) if use_attention else nn.Identity(),
            ResBlock(ch, ch),
        )

        self.decoder_up = nn.ModuleList()
        for i, mult in enumerate(reversed(channel_mult)):
            out_ch = base_channels * mult
            blocks = nn.ModuleList()

            for _ in range(num_res_blocks + 1):  # +1 for upsampling compensation
                blocks.append(ResBlock(ch, out_ch))
                ch = out_ch

            if use_attention and (len(channel_mult) - 1 - i) in attention_levels:
                blocks.append(AttnBlock(ch))

            up = Upsample(ch) if i < len(channel_mult) - 1 else nn.Identity()

            self.decoder_up.append(nn.ModuleDict({
                'blocks': blocks,
                'upsample': up,
            }))

        # Decoder output
        self.decoder_conv_out = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.Conv2d(ch, in_channels, 3, padding=1),
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    @property
    def latent_channels(self) -> int:
        return self._latent_channels

    @property
    def downsample_factor(self) -> int:
        return self._downsample_factor

    def get_latent_size(self, image_size: Tuple[int, int]) -> Tuple[int, int]:
        h, w = image_size
        return h // self.downsample_factor, w // self.downsample_factor

    def encode(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """
        编码图像到潜空间。

        Args:
            x: 图像 (B, C, H, W), 范围 [-1, 1]
            sample: 是否从分布采样 (训练时True, 推理时False)

        Returns:
            潜空间表示 (B, latent_ch, H//factor, W//factor)
        """
        h = self.encoder_conv_in(x)

        for layer in self.encoder_down:
            for block in layer['blocks']:
                h = block(h)
            h = layer['downsample'](h)

        h = self.encoder_mid(h)
        h = self.encoder_conv_out(h)

        mean, logvar = h.chunk(2, dim=1)
        # Tighter clamp to prevent KL explosion
        logvar = logvar.clamp(-10, 5)

        if sample and self.training:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean

        return z

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        解码潜空间到图像。

        Args:
            z: 潜空间 (B, latent_ch, H, W)

        Returns:
            重建图像 (B, C, H*factor, W*factor), 范围 [-1, 1]
        """
        h = self.decoder_conv_in(z)
        h = self.decoder_mid(h)

        for layer in self.decoder_up:
            for block in layer['blocks']:
                h = block(h)
            h = layer['upsample'](h)

        h = self.decoder_conv_out(h)
        return torch.tanh(h)

    def forward(
        self,
        x: torch.Tensor,
        latent_noise_std: float = 0.0,
    ) -> Dict[str, torch.Tensor]:
        """
        前向传播，用于训练。

        Args:
            x: 输入图像 (B, C, H, W), 范围 [-1, 1]
            latent_noise_std: 在latent上添加的噪声标准差
                             训练时设置 > 0 可提高对噪声的鲁棒性

        Returns:
            包含 z, recon, mean, logvar 的字典
        """
        # Encode
        h = self.encoder_conv_in(x)

        for layer in self.encoder_down:
            for block in layer['blocks']:
                h = block(h)
            h = layer['downsample'](h)

        h = self.encoder_mid(h)
        h = self.encoder_conv_out(h)

        mean, logvar = h.chunk(2, dim=1)
        # Tighter clamp to prevent KL explosion
        logvar = logvar.clamp(-10, 5)

        # Reparameterization
        if self.training:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean

        # 添加额外噪声 (训练鲁棒性)
        if latent_noise_std > 0 and self.training:
            z_noisy = z + latent_noise_std * torch.randn_like(z)
        else:
            z_noisy = z

        # Decode
        recon = self.decode(z_noisy)

        return {
            'z': z,
            'recon': recon,
            'mean': mean,
            'logvar': logvar,
        }

    def compute_loss(
        self,
        x: torch.Tensor,
        recon: torch.Tensor,
        mean: torch.Tensor,
        logvar: torch.Tensor,
        kl_weight: float = 1e-6,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        计算VAE损失。

        Args:
            x: 原始图像
            recon: 重建图像
            mean: 编码器均值
            logvar: 编码器对数方差
            kl_weight: KL散度权重 (过拟合场景用很小的值)

        Returns:
            total_loss, metrics_dict
        """
        # 重建损失: L1 + L2
        recon_loss = F.mse_loss(recon, x) + F.l1_loss(recon, x)

        # KL散度 with numerical stability
        # Clamp logvar again to be safe (in case passed from outside)
        logvar_clamped = logvar.clamp(-10, 5)
        # Clamp mean to prevent extreme values
        mean_clamped = mean.clamp(-10, 10)

        kl_per_element = -0.5 * (1 + logvar_clamped - mean_clamped.pow(2) - logvar_clamped.exp())
        # Clamp individual KL values to prevent explosion
        kl_per_element = kl_per_element.clamp(0, 50)
        kl_loss = kl_per_element.mean()

        total_loss = recon_loss + kl_weight * kl_loss

        # Safety check for NaN
        if torch.isnan(total_loss):
            total_loss = recon_loss  # Fall back to recon loss only

        metrics = {
            'loss': total_loss.item(),
            'recon_loss': recon_loss.item(),
            'kl_loss': kl_loss.item(),
        }

        return total_loss, metrics

    def save(self, path: str):
        """保存模型。"""
        torch.save({
            'state_dict': self.state_dict(),
            'config': {
                'latent_channels': self._latent_channels,
                'downsample_factor': self._downsample_factor,
            }
        }, path)

    @classmethod
    def load(cls, path: str, **kwargs) -> 'LightweightVAE':
        """加载模型。"""
        checkpoint = torch.load(path, map_location='cpu')
        model = cls(**kwargs)
        model.load_state_dict(checkpoint['state_dict'])
        return model


# =============================================================================
# VAE Factory
# =============================================================================

def create_vae(
    vae_type: str = "lightweight",
    **kwargs,
) -> nn.Module:
    """
    创建VAE模型。

    Args:
        vae_type: "pretrained" | "lightweight"
        **kwargs: 传递给具体VAE的参数

    Returns:
        VAE模型
    """
    if vae_type == "pretrained":
        return VAEWrapper(**kwargs)
    elif vae_type == "lightweight":
        return LightweightVAE(**kwargs)
    else:
        raise ValueError(f"Unknown VAE type: {vae_type}")
