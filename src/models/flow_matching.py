"""
Flow Matching for conditional image generation.

Flow Matching learns a vector field that transports noise to data along
straight paths. This is simpler and faster to train than diffusion models.

Key advantages:
- Straight trajectories (ODE, not SDE)
- Faster convergence than DDPM
- Simple loss: MSE between predicted and target velocity
- Can use fewer sampling steps

Enhanced with DINOv2 cross-attention conditioning for better semantic understanding.
"""

import math
from typing import Optional, Tuple, List

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class SinusoidalPosEmb(nn.Module):
    """Sinusoidal positional embedding for time."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None] * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class ResBlock(nn.Module):
    """Residual block with time conditioning."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.0):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.GroupNorm(32, in_ch),
            nn.SiLU(),
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
        )
        self.time_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(time_dim, out_ch * 2),
        )
        self.conv2 = nn.Sequential(
            nn.GroupNorm(32, out_ch),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = self.conv1(x)

        # Time conditioning (scale and shift)
        t_out = self.time_mlp(t_emb)[:, :, None, None]
        scale, shift = t_out.chunk(2, dim=1)
        h = h * (1 + scale) + shift

        h = self.conv2(h)
        return h + self.skip(x)


class SelfAttention(nn.Module):
    """Self-attention block."""

    def __init__(self, dim: int, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.scale = (dim // heads) ** -0.5

        self.norm = nn.GroupNorm(32, dim)
        self.qkv = nn.Conv2d(dim, dim * 3, 1)
        self.proj = nn.Conv2d(dim, dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        x_norm = self.norm(x)
        qkv = self.qkv(x_norm)
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (h d) x y -> b h (x y) d', h=self.heads)
        k = rearrange(k, 'b (h d) x y -> b h (x y) d', h=self.heads)
        v = rearrange(v, 'b (h d) x y -> b h (x y) d', h=self.heads)

        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v)

        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=H, y=W)
        return x + self.proj(out)


class CrossAttention(nn.Module):
    """
    Cross-attention block for conditioning.

    Query from spatial features (x), Key/Value from context (e.g., DINOv2 features).
    """

    def __init__(self, dim: int, context_dim: int, heads: int = 8):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.scale = self.head_dim ** -0.5

        self.norm = nn.GroupNorm(32, dim)
        self.norm_context = nn.LayerNorm(context_dim)

        # Query from spatial features
        self.to_q = nn.Conv2d(dim, dim, 1)
        # Key, Value from context
        self.to_kv = nn.Linear(context_dim, dim * 2)

        self.proj = nn.Conv2d(dim, dim, 1)

        # Initialize output projection to zero for residual learning
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Spatial features (B, C, H, W)
            context: Context tokens (B, num_tokens, context_dim)

        Returns:
            Output features (B, C, H, W)
        """
        B, C, H, W = x.shape

        # Normalize
        x_norm = self.norm(x)
        context = self.norm_context(context)

        # Query from spatial features
        q = self.to_q(x_norm)
        q = rearrange(q, 'b (h d) x y -> b h (x y) d', h=self.heads)

        # Key, Value from context
        kv = self.to_kv(context)
        k, v = kv.chunk(2, dim=-1)
        k = rearrange(k, 'b n (h d) -> b h n d', h=self.heads)
        v = rearrange(v, 'b n (h d) -> b h n d', h=self.heads)

        # Attention
        attn = torch.matmul(q, k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        out = torch.matmul(attn, v)

        out = rearrange(out, 'b h (x y) d -> b (h d) x y', x=H, y=W)
        return x + self.proj(out)


class DownBlock(nn.Module):
    """Downsampling block with optional cross-attention."""

    def __init__(self, in_ch: int, out_ch: int, time_dim: int,
                 has_attn: bool = False, has_cross_attn: bool = False,
                 context_dim: int = None, dropout: float = 0.0):
        super().__init__()
        self.res1 = ResBlock(in_ch, out_ch, time_dim, dropout)
        self.res2 = ResBlock(out_ch, out_ch, time_dim, dropout)
        self.attn = SelfAttention(out_ch) if has_attn else nn.Identity()

        # Cross-attention for DINOv2 conditioning
        self.has_cross_attn = has_cross_attn
        if has_cross_attn and context_dim is not None:
            self.cross_attn = CrossAttention(out_ch, context_dim)
        else:
            self.cross_attn = None

        self.downsample = nn.Conv2d(out_ch, out_ch, 3, stride=2, padding=1)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.res1(x, t_emb)
        h = self.res2(h, t_emb)
        h = self.attn(h)

        # Apply cross-attention if available
        if self.cross_attn is not None and context is not None:
            h = self.cross_attn(h, context)

        return self.downsample(h), h


class UpBlock(nn.Module):
    """Upsampling block with optional cross-attention."""

    def __init__(self, in_ch: int, out_ch: int, skip_ch: int, time_dim: int,
                 has_attn: bool = False, has_cross_attn: bool = False,
                 context_dim: int = None, dropout: float = 0.0):
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_ch, in_ch, 4, stride=2, padding=1)
        self.res1 = ResBlock(in_ch + skip_ch, out_ch, time_dim, dropout)
        self.res2 = ResBlock(out_ch, out_ch, time_dim, dropout)
        self.attn = SelfAttention(out_ch) if has_attn else nn.Identity()

        # Cross-attention for DINOv2 conditioning
        self.has_cross_attn = has_cross_attn
        if has_cross_attn and context_dim is not None:
            self.cross_attn = CrossAttention(out_ch, context_dim)
        else:
            self.cross_attn = None

    def forward(self, x: torch.Tensor, skip: torch.Tensor, t_emb: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.upsample(x)
        x = torch.cat([x, skip], dim=1)
        h = self.res1(x, t_emb)
        h = self.res2(h, t_emb)
        h = self.attn(h)

        # Apply cross-attention if available
        if self.cross_attn is not None and context is not None:
            h = self.cross_attn(h, context)

        return h


class MiddleBlock(nn.Module):
    """Middle block with attention and optional cross-attention."""

    def __init__(self, ch: int, time_dim: int, dropout: float = 0.0,
                 has_cross_attn: bool = False, context_dim: int = None):
        super().__init__()
        self.res1 = ResBlock(ch, ch, time_dim, dropout)
        self.attn = SelfAttention(ch)

        # Cross-attention for DINOv2 conditioning
        self.has_cross_attn = has_cross_attn
        if has_cross_attn and context_dim is not None:
            self.cross_attn = CrossAttention(ch, context_dim)
        else:
            self.cross_attn = None

        self.res2 = ResBlock(ch, ch, time_dim, dropout)

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor,
                context: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.res1(x, t_emb)
        h = self.attn(h)

        # Apply cross-attention if available
        if self.cross_attn is not None and context is not None:
            h = self.cross_attn(h, context)

        h = self.res2(h, t_emb)
        return h


class FlowMatchingUNet(nn.Module):
    """
    UNet for Flow Matching velocity prediction with hybrid conditioning.

    Predicts the velocity field v(x_t, t, c) that transports
    noise x_0 to data x_1 along straight paths.

    Supports two conditioning modes:
    1. Concat: VAE latent concatenated to input (pixel-aligned, low-level)
    2. Cross-attention: DINOv2 features via cross-attention (semantic, high-level)

    When use_dino_condition=True:
    - Still concat VAE latent for pixel-aligned details
    - Add cross-attention to DINOv2 features for semantic understanding
    - DINOv2 provides rich semantic features that VAE cannot capture

    Args:
        in_channels: Input latent channels
        out_channels: Output channels (same as input)
        base_channels: Base channel count
        channel_mult: Channel multipliers for each level
        num_res_blocks: Number of residual blocks per level
        attention_levels: Which levels to use self-attention (0-indexed)
        condition_channels: Channels in condition latent (for concat)
        dropout: Dropout rate
        use_dino_condition: Whether to use DINOv2 cross-attention conditioning
        dino_context_dim: Dimension of DINOv2 context features
        cross_attn_levels: Which levels to apply cross-attention (0-indexed)
    """

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: int = 8,
        base_channels: int = 128,
        channel_mult: Tuple[int, ...] = (1, 2, 4),
        num_res_blocks: int = 2,
        attention_levels: Tuple[int, ...] = (1, 2),
        condition_channels: int = 8,
        dropout: float = 0.0,
        # DINOv2 conditioning
        use_dino_condition: bool = False,
        dino_context_dim: int = 768,
        cross_attn_levels: Optional[Tuple[int, ...]] = None,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.condition_channels = condition_channels
        self.use_dino_condition = use_dino_condition
        self.dino_context_dim = dino_context_dim
        time_dim = base_channels * 4

        # Default cross-attention levels: same as self-attention levels
        if cross_attn_levels is None:
            cross_attn_levels = attention_levels
        self.cross_attn_levels = cross_attn_levels

        # Time embedding
        self.time_embed = nn.Sequential(
            SinusoidalPosEmb(base_channels),
            nn.Linear(base_channels, time_dim),
            nn.SiLU(),
            nn.Linear(time_dim, time_dim),
        )

        # Input projection: concat x and condition
        # x: in_channels, condition: condition_channels
        self.conv_in = nn.Conv2d(in_channels + condition_channels, base_channels, 3, padding=1)

        # Downsampling
        self.down_blocks = nn.ModuleList()
        channels = [base_channels]
        ch = base_channels

        for i, mult in enumerate(channel_mult):
            out_ch = base_channels * mult
            has_attn = i in attention_levels
            has_cross_attn = use_dino_condition and (i in cross_attn_levels)
            self.down_blocks.append(
                DownBlock(ch, out_ch, time_dim,
                         has_attn=has_attn,
                         has_cross_attn=has_cross_attn,
                         context_dim=dino_context_dim if has_cross_attn else None,
                         dropout=dropout)
            )
            ch = out_ch
            channels.append(ch)

        # Middle - always use cross-attention if DINOv2 is enabled
        self.middle = MiddleBlock(
            ch, time_dim, dropout=dropout,
            has_cross_attn=use_dino_condition,
            context_dim=dino_context_dim if use_dino_condition else None
        )

        # Upsampling
        self.up_blocks = nn.ModuleList()
        for i, mult in enumerate(reversed(channel_mult)):
            out_ch = base_channels * mult
            skip_ch = channels.pop()
            level_idx = len(channel_mult) - 1 - i
            has_attn = level_idx in attention_levels
            has_cross_attn = use_dino_condition and (level_idx in cross_attn_levels)
            self.up_blocks.append(
                UpBlock(ch, out_ch, skip_ch, time_dim,
                       has_attn=has_attn,
                       has_cross_attn=has_cross_attn,
                       context_dim=dino_context_dim if has_cross_attn else None,
                       dropout=dropout)
            )
            ch = out_ch

        # Output projection
        self.conv_out = nn.Sequential(
            nn.GroupNorm(32, ch),
            nn.SiLU(),
            nn.Conv2d(ch, out_channels, 3, padding=1),
        )

        # Initialize output to zero (important for flow matching)
        nn.init.zeros_(self.conv_out[-1].weight)
        nn.init.zeros_(self.conv_out[-1].bias)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
        dino_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict velocity field.

        Args:
            x: Noisy latent at time t, shape (B, C, H, W)
            t: Time in [0, 1], shape (B,)
            condition: Condition latent (VAE), shape (B, C, H, W)
            dino_context: DINOv2 features for cross-attention, shape (B, num_tokens, dino_dim)
                         Only used if use_dino_condition=True

        Returns:
            Predicted velocity, shape (B, C, H, W)
        """
        # Time embedding
        t_emb = self.time_embed(t)

        # Concat input and VAE condition (pixel-aligned conditioning)
        h = torch.cat([x, condition], dim=1)
        h = self.conv_in(h)

        # Downsample (with optional cross-attention to DINOv2)
        skips = []
        for block in self.down_blocks:
            h, skip = block(h, t_emb, context=dino_context)
            skips.append(skip)

        # Middle (with optional cross-attention to DINOv2)
        h = self.middle(h, t_emb, context=dino_context)

        # Upsample (with optional cross-attention to DINOv2)
        for block in self.up_blocks:
            skip = skips.pop()
            h = block(h, skip, t_emb, context=dino_context)

        # Output
        return self.conv_out(h)


class FlowMatchingScheduler:
    """
    Scheduler for Flow Matching sampling.

    Uses OT (Optimal Transport) path:
    x_t = (1 - t) * x_0 + t * x_1

    where x_0 is noise and x_1 is data.
    """

    def __init__(self, num_steps: int = 50, sigma_min: float = 1e-4):
        self.num_steps = num_steps
        self.sigma_min = sigma_min

    def get_train_tuple(
        self,
        x1: torch.Tensor,  # data
        x0: torch.Tensor = None,  # noise (optional, will sample if None)
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Get training tuple (x_t, t, target_velocity).

        The target velocity for OT path is: v = x_1 - x_0
        """
        if x0 is None:
            x0 = torch.randn_like(x1)

        # Sample time uniformly
        t = torch.rand(x1.shape[0], device=x1.device)

        # Interpolate: x_t = (1-t)*x_0 + t*x_1
        t_expand = t[:, None, None, None]
        x_t = (1 - t_expand) * x0 + t_expand * x1

        # Target velocity: v = x_1 - x_0
        velocity = x1 - x0

        return x_t, t, velocity

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        condition: torch.Tensor,
        device: torch.device,
        num_steps: int = None,
        dino_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Sample using Euler method.

        Args:
            model: Flow matching model
            shape: Output shape (B, C, H, W)
            condition: Condition tensor (VAE latent)
            device: Device
            num_steps: Number of steps (default: self.num_steps)
            dino_context: Optional DINOv2 context for cross-attention

        Returns:
            Generated samples
        """
        num_steps = num_steps or self.num_steps

        # Start from noise
        x = torch.randn(shape, device=device)

        # Time steps from 0 to 1
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((shape[0],), i / num_steps, device=device)

            # Predict velocity (with optional DINOv2 context)
            v = model(x, t, condition, dino_context=dino_context)

            # Euler step
            x = x + v * dt

        return x

    @torch.no_grad()
    def sample_midpoint(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        condition: torch.Tensor,
        device: torch.device,
        num_steps: int = None,
        dino_context: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Sample using midpoint method (more accurate).
        """
        num_steps = num_steps or self.num_steps

        x = torch.randn(shape, device=device)
        dt = 1.0 / num_steps

        for i in range(num_steps):
            t = torch.full((shape[0],), i / num_steps, device=device)
            t_mid = torch.full((shape[0],), (i + 0.5) / num_steps, device=device)

            # Midpoint method (with optional DINOv2 context)
            v = model(x, t, condition, dino_context=dino_context)
            x_mid = x + v * (dt / 2)
            v_mid = model(x_mid, t_mid, condition, dino_context=dino_context)
            x = x + v_mid * dt

        return x
