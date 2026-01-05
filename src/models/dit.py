"""
Diffusion Transformer (DiT) implementation.

Based on "Scalable Diffusion Models with Transformers" (Peebles & Xie, 2022)
with modifications for conditional image generation from segmentation masks.

Supports three condition injection modes:
- concat: Concatenate condition with input (original)
- add: Add projected condition to input
- cross_attention: Use cross-attention to attend to condition (recommended)
"""

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply adaptive layer norm modulation."""
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    Uses sinusoidal positional encoding.
    """

    def __init__(self, hidden_size: int, frequency_embedding_size: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t: torch.Tensor, dim: int, max_period: int = 10000) -> torch.Tensor:
        """
        Create sinusoidal timestep embeddings.

        Args:
            t: 1D tensor of timesteps (B,)
            dim: Embedding dimension
            max_period: Maximum period for frequencies

        Returns:
            Embedding tensor (B, dim)
        """
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half
        )
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size)
        t_emb = self.mlp(t_freq)
        return t_emb


class PatchEmbed(nn.Module):
    """
    Embed 2D image patches into 1D sequence.
    """

    def __init__(
        self,
        patch_size: int = 2,
        in_channels: int = 4,
        embed_dim: int = 768,
        bias: bool = True,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv2d(
            in_channels, embed_dim,
            kernel_size=patch_size, stride=patch_size, bias=bias
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, C, H, W)

        Returns:
            (B, N, D) where N = H*W / patch_size^2
        """
        x = self.proj(x)  # (B, D, H', W')
        x = rearrange(x, 'b d h w -> b (h w) d')
        return x


class Attention(nn.Module):
    """
    Multi-head self-attention.
    """

    def __init__(
        self,
        dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class CrossAttention(nn.Module):
    """
    Multi-head cross-attention.
    Query from x, Key/Value from context.
    """

    def __init__(
        self,
        dim: int,
        context_dim: Optional[int] = None,
        num_heads: int = 8,
        qkv_bias: bool = True,
        attn_drop: float = 0.0,
        proj_drop: float = 0.0,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        context_dim = context_dim or dim

        self.to_q = nn.Linear(dim, dim, bias=qkv_bias)
        self.to_kv = nn.Linear(context_dim, dim * 2, bias=qkv_bias)
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x: torch.Tensor, context: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Query tokens (B, N, D)
            context: Key/Value tokens (B, M, D_context)

        Returns:
            Output tokens (B, N, D)
        """
        B, N, C = x.shape
        M = context.shape[1]

        q = self.to_q(x).reshape(B, N, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.to_kv(context).reshape(B, M, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        k, v = kv.unbind(0)

        # Scaled dot-product attention
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)

        x = (attn @ v).transpose(1, 2).reshape(B, N, C)
        x = self.proj(x)
        x = self.proj_drop(x)

        return x


class Mlp(nn.Module):
    """MLP block with GELU activation."""

    def __init__(
        self,
        in_features: int,
        hidden_features: Optional[int] = None,
        out_features: Optional[int] = None,
        drop: float = 0.0,
    ):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features * 4

        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop(x)
        x = self.fc2(x)
        x = self.drop(x)
        return x


class DiTBlock(nn.Module):
    """
    DiT block with adaptive layer norm (adaLN-Zero).

    Contains:
    - Self-attention with adaLN modulation
    - MLP with adaLN modulation
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(hidden_size, hidden_features=mlp_hidden, drop=drop)

        # AdaLN modulation
        # Outputs: shift1, scale1, gate1, shift2, scale2, gate2
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Input tokens (B, N, D)
            c: Conditioning embedding (B, D)

        Returns:
            Output tokens (B, N, D)
        """
        # Get modulation parameters
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(6, dim=1)

        # Attention block
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa)
        )

        # MLP block
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )

        return x


class DiTCrossAttnBlock(nn.Module):
    """
    DiT block with cross-attention for condition injection.

    Contains:
    - Self-attention with adaLN modulation
    - Cross-attention to condition
    - MLP with adaLN modulation
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        context_dim: Optional[int] = None,
        mlp_ratio: float = 4.0,
        drop: float = 0.0,
    ):
        super().__init__()
        context_dim = context_dim or hidden_size

        # Self-attention
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, attn_drop=drop, proj_drop=drop)

        # Cross-attention
        self.norm_cross = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.cross_attn = CrossAttention(
            hidden_size, context_dim=context_dim, num_heads=num_heads,
            attn_drop=drop, proj_drop=drop
        )

        # MLP
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = Mlp(hidden_size, hidden_features=mlp_hidden, drop=drop)

        # AdaLN modulation for self-attn, cross-attn, and MLP
        # Outputs: shift1, scale1, gate1 (self-attn)
        #          shift_cross, scale_cross, gate_cross (cross-attn)
        #          shift2, scale2, gate2 (MLP)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 9 * hidden_size),
        )

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            x: Input tokens (B, N, D)
            c: Timestep conditioning embedding (B, D)
            context: Condition tokens for cross-attention (B, M, D)

        Returns:
            Output tokens (B, N, D)
        """
        # Get modulation parameters (9 total)
        modulation = self.adaLN_modulation(c).chunk(9, dim=1)
        shift_msa, scale_msa, gate_msa = modulation[0], modulation[1], modulation[2]
        shift_cross, scale_cross, gate_cross = modulation[3], modulation[4], modulation[5]
        shift_mlp, scale_mlp, gate_mlp = modulation[6], modulation[7], modulation[8]

        # Self-attention block
        x = x + gate_msa.unsqueeze(1) * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa)
        )

        # Cross-attention block
        x = x + gate_cross.unsqueeze(1) * self.cross_attn(
            modulate(self.norm_cross(x), shift_cross, scale_cross),
            context
        )

        # MLP block
        x = x + gate_mlp.unsqueeze(1) * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )

        return x


class FinalLayer(nn.Module):
    """
    Final layer of DiT.

    Projects tokens back to patch predictions with adaLN modulation.
    """

    def __init__(self, hidden_size: int, patch_size: int, out_channels: int):
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size),
        )

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x


class DiT(nn.Module):
    """
    Diffusion Transformer for conditional image generation.

    Takes noisy latents and segmentation condition, predicts noise.

    Supports three condition injection modes:
    - "concat": Concatenate condition with input channels
    - "add": Add projected condition to input
    - "cross_attention": Use cross-attention (recommended for inpainting)
    """

    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 4,
        hidden_size: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        patch_size: int = 2,
        condition_channels: int = 4,
        condition_type: str = "cross_attention",  # concat, add, cross_attention
        learn_sigma: bool = False,
        drop: float = 0.0,
    ):
        """
        Args:
            in_channels: Input latent channels
            out_channels: Output channels (same as input for noise prediction)
            hidden_size: Transformer hidden dimension
            depth: Number of transformer blocks
            num_heads: Number of attention heads
            mlp_ratio: MLP hidden dimension ratio
            patch_size: Patch size for embedding
            condition_channels: Channels in condition latent
            condition_type: How to inject condition ('concat', 'add', or 'cross_attention')
            learn_sigma: Whether to predict variance
            drop: Dropout rate
        """
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels * 2 if learn_sigma else out_channels
        self.hidden_size = hidden_size
        self.patch_size = patch_size
        self.condition_type = condition_type
        self.learn_sigma = learn_sigma
        self.depth = depth

        # Determine input channels based on condition type
        if condition_type == "concat":
            patch_in_channels = in_channels + condition_channels
        else:
            patch_in_channels = in_channels

        # Patch embedding for input
        self.x_embedder = PatchEmbed(
            patch_size=patch_size,
            in_channels=patch_in_channels,
            embed_dim=hidden_size,
        )

        # Timestep embedding
        self.t_embedder = TimestepEmbedder(hidden_size)

        # Condition processing based on type
        if condition_type == "add":
            self.cond_proj = nn.Sequential(
                nn.Conv2d(condition_channels, in_channels, 1),
                nn.SiLU(),
                nn.Conv2d(in_channels, in_channels, 1),
            )
        elif condition_type == "cross_attention":
            # Condition embedder for cross-attention
            self.cond_embedder = PatchEmbed(
                patch_size=patch_size,
                in_channels=condition_channels,
                embed_dim=hidden_size,
            )

        # Positional embedding cache (separate for x and condition)
        self._pos_embed_cache = {}  # {(h, w): pos_embed}

        # Transformer blocks
        if condition_type == "cross_attention":
            self.blocks = nn.ModuleList([
                DiTCrossAttnBlock(
                    hidden_size, num_heads,
                    context_dim=hidden_size,
                    mlp_ratio=mlp_ratio, drop=drop
                )
                for _ in range(depth)
            ])
        else:
            self.blocks = nn.ModuleList([
                DiTBlock(hidden_size, num_heads, mlp_ratio, drop)
                for _ in range(depth)
            ])

        # Final layer
        self.final_layer = FinalLayer(
            hidden_size, patch_size, self.out_channels
        )

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize weights with DiT-specific initialization."""
        # Initialize transformer layers
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

        self.apply(_basic_init)

        # Initialize patch embedding like nn.Linear
        nn.init.xavier_uniform_(self.x_embedder.proj.weight.view(
            self.x_embedder.proj.weight.shape[0], -1
        ))
        nn.init.zeros_(self.x_embedder.proj.bias)

        # Initialize condition embedder if cross-attention
        if self.condition_type == "cross_attention":
            nn.init.xavier_uniform_(self.cond_embedder.proj.weight.view(
                self.cond_embedder.proj.weight.shape[0], -1
            ))
            nn.init.zeros_(self.cond_embedder.proj.bias)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)

        # Zero-out final layer
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def _get_pos_embed(self, h: int, w: int, device: torch.device) -> torch.Tensor:
        """Get or create positional embeddings for given size."""
        size = (h, w)

        if size not in self._pos_embed_cache:
            # Create 2D sinusoidal positional embeddings
            pos_embed = self._create_2d_sincos_pos_embed(
                self.hidden_size, h, w, device
            )
            self._pos_embed_cache[size] = pos_embed

        return self._pos_embed_cache[size]

    def _create_2d_sincos_pos_embed(
        self,
        embed_dim: int,
        h: int,
        w: int,
        device: torch.device,
    ) -> torch.Tensor:
        """Create 2D sinusoidal positional embeddings."""
        grid_h = torch.arange(h, device=device, dtype=torch.float32)
        grid_w = torch.arange(w, device=device, dtype=torch.float32)
        grid = torch.meshgrid(grid_h, grid_w, indexing='ij')
        grid = torch.stack(grid, dim=0).reshape(2, -1)  # (2, h*w)

        embed_dim_half = embed_dim // 2
        omega = torch.arange(embed_dim_half // 2, device=device, dtype=torch.float32)
        omega = 1.0 / (10000 ** (omega / (embed_dim_half // 2)))

        # Use outer product: (h*w,) x (embed_dim_half//2,) -> (h*w, embed_dim_half//2)
        out_h = grid[0].unsqueeze(1) * omega.unsqueeze(0)  # (h*w, embed_dim_half//2)
        out_w = grid[1].unsqueeze(1) * omega.unsqueeze(0)  # (h*w, embed_dim_half//2)

        pos_embed = torch.cat([
            torch.sin(out_h), torch.cos(out_h),
            torch.sin(out_w), torch.cos(out_w),
        ], dim=1)  # (h*w, embed_dim)

        return pos_embed.unsqueeze(0)  # (1, N, D)

    def unpatchify(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        """
        Convert patch predictions back to image.

        Args:
            x: (B, N, patch_size**2 * C)
            h, w: Number of patches in height and width

        Returns:
            (B, C, H, W) where H = h * patch_size, W = w * patch_size
        """
        p = self.patch_size
        c = self.out_channels

        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum('bhwpqc->bchpwq', x)
        x = x.reshape(x.shape[0], c, h * p, w * p)

        return x

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        condition: torch.Tensor,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Noisy latent (B, C, H, W)
            t: Timesteps (B,)
            condition: Condition latent (B, C_cond, H, W)

        Returns:
            Predicted noise (B, C, H, W)
        """
        B, C, H, W = x.shape

        # Compute patch grid size
        h = H // self.patch_size
        w = W // self.patch_size

        # Prepare condition based on type
        if self.condition_type == "concat":
            x = torch.cat([x, condition], dim=1)
            context = None
        elif self.condition_type == "add":
            x = x + self.cond_proj(condition)
            context = None
        elif self.condition_type == "cross_attention":
            # Embed condition for cross-attention
            context = self.cond_embedder(condition)  # (B, N, D)
            # Use condition's spatial size for its position embedding
            cond_h = condition.shape[2] // self.patch_size
            cond_w = condition.shape[3] // self.patch_size
            cond_pos_embed = self._get_pos_embed(cond_h, cond_w, context.device)
            context = context + cond_pos_embed

        # Patch embedding
        x = self.x_embedder(x)  # (B, N, D)

        # Add positional embedding
        pos_embed = self._get_pos_embed(h, w, x.device)
        x = x + pos_embed

        # Timestep embedding
        t_emb = self.t_embedder(t)  # (B, D)

        # Transformer blocks
        if self.condition_type == "cross_attention":
            for block in self.blocks:
                x = block(x, t_emb, context)
        else:
            for block in self.blocks:
                x = block(x, t_emb)

        # Final layer
        x = self.final_layer(x, t_emb)  # (B, N, patch_size**2 * C)

        # Unpatchify
        x = self.unpatchify(x, h, w)  # (B, C, H, W)

        return x


def create_dit_model(config) -> DiT:
    """Create DiT model from config."""
    dit_cfg = config.dit

    return DiT(
        in_channels=dit_cfg.in_channels,
        out_channels=dit_cfg.out_channels,
        hidden_size=dit_cfg.hidden_size,
        depth=dit_cfg.depth,
        num_heads=dit_cfg.num_heads,
        mlp_ratio=dit_cfg.mlp_ratio,
        patch_size=dit_cfg.patch_size,
        condition_channels=dit_cfg.condition_channels,
        condition_type=dit_cfg.condition_type,
        learn_sigma=dit_cfg.learn_sigma,
    )
