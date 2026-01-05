"""
DINOv2-based Condition Encoder for Flow Matching.

Uses DINOv2 to extract rich semantic features from condition images,
which provides better conditioning than VAE latent for mask-to-image generation.

Key design choices:
1. Multi-scale features: Extract features at multiple resolutions for UNet injection
2. Feature projection: Project DINOv2 features to match UNet channel dimensions
3. Spatial alignment: Reshape patch tokens to 2D feature maps for spatial conditioning
"""

from __future__ import annotations  # For Python 3.8 compatibility with type hints

import math
import os
import sys
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DINOv2ConditionEncoder(nn.Module):
    """
    DINOv2-based condition encoder that extracts multi-scale features.

    DINOv2 provides:
    - Strong semantic features from self-supervised pretraining
    - Patch tokens with spatial correspondence
    - [CLS] token for global image understanding

    For a 224x224 input with patch_size=14:
    - Patch grid: 16x16 = 256 patches
    - Feature dim: 384 (small), 768 (base), 1024 (large), 1536 (giant)

    Args:
        model_name: DINOv2 model variant ('dinov2_vits14', 'dinov2_vitb14', etc.)
        output_channels: List of output channels for each scale level
        freeze_backbone: Whether to freeze DINOv2 weights
        use_registers: Whether to use register tokens (dinov2 with registers)
    """

    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        output_channels: List[int] = [256, 512, 1024],
        freeze_backbone: bool = True,
        use_registers: bool = False,
        input_size: int = 256,
    ):
        super().__init__()

        self.model_name = model_name
        self.output_channels = output_channels
        self.freeze_backbone = freeze_backbone
        self.input_size = input_size

        # Load DINOv2 model
        self.dinov2 = self._load_dinov2(model_name, use_registers)

        # Get DINOv2 feature dimension
        self.dino_dim = self.dinov2.embed_dim
        self.patch_size = self.dinov2.patch_size

        # Calculate patch grid size
        self.patch_grid_size = input_size // self.patch_size  # e.g., 256/14 = 18

        if freeze_backbone:
            self.dinov2.eval()
            for param in self.dinov2.parameters():
                param.requires_grad = False

        # Multi-scale feature projectors
        # Each projector converts DINOv2 features to the required output channel size
        self.projectors = nn.ModuleList()
        for out_ch in output_channels:
            self.projectors.append(
                nn.Sequential(
                    nn.Linear(self.dino_dim, out_ch),
                    nn.LayerNorm(out_ch),
                    nn.GELU(),
                    nn.Linear(out_ch, out_ch),
                )
            )

        # Global feature projector (from CLS token)
        self.global_proj = nn.Sequential(
            nn.Linear(self.dino_dim, output_channels[-1]),
            nn.LayerNorm(output_channels[-1]),
            nn.GELU(),
            nn.Linear(output_channels[-1], output_channels[-1]),
        )

        # Learnable scale factors for each level
        self.scale_factors = nn.ParameterList([
            nn.Parameter(torch.ones(1) * 0.1) for _ in output_channels
        ])

    def _load_dinov2(self, model_name: str, use_registers: bool) -> nn.Module:
        """
        Load DINOv2 model using timm (recommended for Python 3.8 compatibility).

        Falls back to torch.hub if timm is not available.
        """
        # Map model names to timm names
        timm_model_map = {
            'dinov2_vits14': 'vit_small_patch14_dinov2.lvd142m',
            'dinov2_vitb14': 'vit_base_patch14_dinov2.lvd142m',
            'dinov2_vitl14': 'vit_large_patch14_dinov2.lvd142m',
            'dinov2_vitg14': 'vit_giant_patch14_dinov2.lvd142m',
            # With registers
            'dinov2_vits14_reg': 'vit_small_patch14_reg4_dinov2.lvd142m',
            'dinov2_vitb14_reg': 'vit_base_patch14_reg4_dinov2.lvd142m',
            'dinov2_vitl14_reg': 'vit_large_patch14_reg4_dinov2.lvd142m',
            'dinov2_vitg14_reg': 'vit_giant_patch14_reg4_dinov2.lvd142m',
        }

        if use_registers:
            model_name = model_name + "_reg"

        # Try loading with timm first (Python 3.8 compatible)
        try:
            import timm
            timm_name = timm_model_map.get(model_name)
            if timm_name:
                print(f"Loading DINOv2 via timm: {timm_name}")
                # Use dynamic_img_size=True to allow variable input sizes
                model = timm.create_model(
                    timm_name,
                    pretrained=True,
                    dynamic_img_size=True,  # Allow variable input sizes
                )
                # timm models have different attribute names
                if not hasattr(model, 'embed_dim'):
                    model.embed_dim = model.num_features
                if not hasattr(model, 'patch_size'):
                    model.patch_size = 14  # DINOv2 uses 14x14 patches
                return model
        except ImportError:
            print("timm not available, falling back to torch.hub")
        except Exception as e:
            print(f"Failed to load via timm: {e}, falling back to torch.hub")

        # Fallback to torch.hub (may fail on Python 3.8)
        try:
            model = torch.hub.load('facebookresearch/dinov2', model_name, trust_repo=True)
        except Exception as e:
            print(f"Failed to load {model_name} from torch hub: {e}")
            raise RuntimeError(
                f"Could not load DINOv2 model '{model_name}'. "
                "Please install timm: pip install timm>=0.9.0"
            )

        return model

    def _extract_features(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Extract features from DINOv2.

        Args:
            x: Input image (B, 3, H, W), normalized to [-1, 1]

        Returns:
            patch_tokens: (B, num_patches, dim)
            cls_token: (B, dim)
        """
        # DINOv2 expects ImageNet normalization
        # Convert from [-1, 1] to [0, 1] then apply ImageNet normalization
        x = (x + 1) / 2  # [-1, 1] -> [0, 1]

        # ImageNet normalization
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std

        # Resize to match DINOv2 expected input (must be divisible by patch_size)
        H, W = x.shape[2], x.shape[3]
        target_H = (H // self.patch_size) * self.patch_size
        target_W = (W // self.patch_size) * self.patch_size

        if H != target_H or W != target_W:
            x = F.interpolate(x, size=(target_H, target_W), mode='bilinear', align_corners=False)

        # Extract features
        if self.freeze_backbone:
            with torch.no_grad():
                features = self._forward_features(x)
        else:
            features = self._forward_features(x)

        # Handle different output formats
        if isinstance(features, dict):
            # torch.hub DINOv2 format
            cls_token = features.get('x_norm_clstoken', features.get('cls_token'))
            patch_tokens = features.get('x_norm_patchtokens', features.get('patch_tokens'))
            if patch_tokens is None:
                all_tokens = features.get('x_prenorm', features.get('x'))
                cls_token = all_tokens[:, 0]
                patch_tokens = all_tokens[:, 1:]
        else:
            # timm format: returns (B, 1+num_patches, dim)
            cls_token = features[:, 0]
            patch_tokens = features[:, 1:]

        return patch_tokens, cls_token

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through DINOv2, handling different model interfaces."""
        # Try timm-style forward_features first
        if hasattr(self.dinov2, 'forward_features'):
            return self.dinov2.forward_features(x)

        # Fallback: manual forward for timm models
        # This handles the case where forward_features returns pooled output
        x = self.dinov2.patch_embed(x)
        x = self.dinov2._pos_embed(x)
        x = self.dinov2.patch_drop(x)
        x = self.dinov2.norm_pre(x)
        x = self.dinov2.blocks(x)
        x = self.dinov2.norm(x)
        return x

    def forward(
        self,
        condition: torch.Tensor,
        target_sizes: Optional[List[Tuple[int, int]]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Extract multi-scale DINOv2 features from condition image.

        Args:
            condition: Condition image (B, 3, H, W), normalized to [-1, 1]
            target_sizes: Optional list of (H, W) for each scale level
                         If None, uses default sizes based on UNet structure

        Returns:
            Dictionary containing:
            - 'features': List of feature maps at different scales
            - 'global': Global feature from CLS token (B, C)
        """
        B = condition.shape[0]

        # Extract DINOv2 features
        patch_tokens, cls_token = self._extract_features(condition)

        # patch_tokens: (B, num_patches, dino_dim)
        num_patches = patch_tokens.shape[1]
        grid_size = int(math.sqrt(num_patches))

        # Reshape to 2D feature map: (B, num_patches, dim) -> (B, dim, H, W)
        patch_features = patch_tokens.transpose(1, 2).reshape(B, self.dino_dim, grid_size, grid_size)

        # Generate multi-scale features
        features = []
        for i, (projector, scale) in enumerate(zip(self.projectors, self.scale_factors)):
            # Project features
            # (B, dino_dim, H, W) -> (B, H, W, dino_dim) -> project -> (B, H, W, out_ch)
            feat = patch_features.permute(0, 2, 3, 1)  # (B, H, W, dino_dim)
            feat = projector(feat)  # (B, H, W, out_ch)
            feat = feat.permute(0, 3, 1, 2)  # (B, out_ch, H, W)

            # Resize to target size if specified
            if target_sizes is not None and i < len(target_sizes):
                target_h, target_w = target_sizes[i]
                if feat.shape[2] != target_h or feat.shape[3] != target_w:
                    feat = F.interpolate(feat, size=(target_h, target_w), mode='bilinear', align_corners=False)

            # Apply learnable scale
            feat = feat * scale
            features.append(feat)

        # Project global feature
        global_feat = self.global_proj(cls_token)  # (B, out_ch)

        return {
            'features': features,
            'global': global_feat,
            'patch_tokens': patch_tokens,  # Raw patch tokens for cross-attention
        }


class DINOv2CrossAttentionEncoder(nn.Module):
    """
    DINOv2 encoder optimized for cross-attention conditioning.

    Instead of multi-scale spatial features, this provides:
    1. Projected patch tokens for cross-attention in UNet
    2. Global conditioning via CLS token

    This is more flexible and allows the UNet to learn where to attend.
    """

    def __init__(
        self,
        model_name: str = "dinov2_vitb14",
        context_dim: int = 768,  # Dimension for cross-attention
        freeze_backbone: bool = True,
        num_layers_to_use: int = 4,  # Use features from last N layers
    ):
        super().__init__()

        self.model_name = model_name
        self.context_dim = context_dim
        self.freeze_backbone = freeze_backbone
        self.num_layers_to_use = num_layers_to_use

        # Load DINOv2
        self.dinov2 = self._load_dinov2(model_name)
        self.dino_dim = self.dinov2.embed_dim
        self.patch_size = self.dinov2.patch_size

        if freeze_backbone:
            self.dinov2.eval()
            for param in self.dinov2.parameters():
                param.requires_grad = False

        # Project DINOv2 features to context dimension
        self.context_proj = nn.Sequential(
            nn.Linear(self.dino_dim, context_dim),
            nn.LayerNorm(context_dim),
            nn.GELU(),
            nn.Linear(context_dim, context_dim),
        )

        # Learnable positional embedding for condition tokens
        # Max 32x32 = 1024 patches
        self.pos_embed = nn.Parameter(torch.randn(1, 1024, context_dim) * 0.02)

        # Layer norm for output
        self.output_norm = nn.LayerNorm(context_dim)

    def _load_dinov2(self, model_name: str) -> nn.Module:
        """
        Load DINOv2 model using timm (recommended for Python 3.8 compatibility).
        """
        # Map model names to timm names
        timm_model_map = {
            'dinov2_vits14': 'vit_small_patch14_dinov2.lvd142m',
            'dinov2_vitb14': 'vit_base_patch14_dinov2.lvd142m',
            'dinov2_vitl14': 'vit_large_patch14_dinov2.lvd142m',
            'dinov2_vitg14': 'vit_giant_patch14_dinov2.lvd142m',
        }

        # Try loading with timm first (Python 3.8 compatible)
        try:
            import timm
            timm_name = timm_model_map.get(model_name)
            if timm_name:
                print(f"Loading DINOv2 via timm: {timm_name}")
                # Use dynamic_img_size=True to allow variable input sizes
                model = timm.create_model(
                    timm_name,
                    pretrained=True,
                    dynamic_img_size=True,  # Allow variable input sizes
                )
                # timm models have different attribute names
                if not hasattr(model, 'embed_dim'):
                    model.embed_dim = model.num_features
                if not hasattr(model, 'patch_size'):
                    model.patch_size = 14  # DINOv2 uses 14x14 patches
                return model
        except ImportError:
            print("timm not available, falling back to torch.hub")
        except Exception as e:
            print(f"Failed to load via timm: {e}, falling back to torch.hub")

        # Fallback to torch.hub
        try:
            model = torch.hub.load('facebookresearch/dinov2', model_name, trust_repo=True)
        except Exception as e:
            raise RuntimeError(
                f"Could not load DINOv2 model '{model_name}'. "
                "Please install timm: pip install timm>=0.9.0"
            )
        return model

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        """
        Extract DINOv2 features for cross-attention.

        Args:
            condition: (B, 3, H, W) normalized to [-1, 1]

        Returns:
            context: (B, num_tokens, context_dim) for cross-attention
        """
        B = condition.shape[0]

        # Normalize for DINOv2
        x = (condition + 1) / 2
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x = (x - mean) / std

        # Ensure size is divisible by patch_size
        H, W = x.shape[2], x.shape[3]
        target_H = (H // self.patch_size) * self.patch_size
        target_W = (W // self.patch_size) * self.patch_size
        if H != target_H or W != target_W:
            x = F.interpolate(x, size=(target_H, target_W), mode='bilinear', align_corners=False)

        # Extract features
        if self.freeze_backbone:
            with torch.no_grad():
                features = self._forward_features(x)
        else:
            features = self._forward_features(x)

        # Get patch tokens (skip CLS token)
        if isinstance(features, dict):
            patch_tokens = features.get('x_norm_patchtokens')
            if patch_tokens is None:
                all_tokens = features.get('x_prenorm', features.get('x'))
                patch_tokens = all_tokens[:, 1:]
        else:
            # timm format: (B, 1+num_patches, dim)
            patch_tokens = features[:, 1:]

        # Project to context dimension
        context = self.context_proj(patch_tokens)  # (B, num_patches, context_dim)

        # Add positional embedding
        num_patches = context.shape[1]
        context = context + self.pos_embed[:, :num_patches, :]

        # Final norm
        context = self.output_norm(context)

        return context

    def _forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through DINOv2, handling different model interfaces."""
        # Try timm-style forward_features first
        if hasattr(self.dinov2, 'forward_features'):
            return self.dinov2.forward_features(x)

        # Fallback: manual forward for timm models
        x = self.dinov2.patch_embed(x)
        x = self.dinov2._pos_embed(x)
        x = self.dinov2.patch_drop(x)
        x = self.dinov2.norm_pre(x)
        x = self.dinov2.blocks(x)
        x = self.dinov2.norm(x)
        return x


class HybridConditionEncoder(nn.Module):
    """
    Hybrid encoder combining VAE latent and DINOv2 features.

    This provides:
    1. VAE latent for pixel-aligned low-level features (concat with input)
    2. DINOv2 features for semantic understanding (cross-attention)

    Best of both worlds for conditional generation.
    """

    def __init__(
        self,
        dino_model: str = "dinov2_vitb14",
        context_dim: int = 512,
        freeze_dino: bool = True,
    ):
        super().__init__()

        # DINOv2 for semantic features
        self.dino_encoder = DINOv2CrossAttentionEncoder(
            model_name=dino_model,
            context_dim=context_dim,
            freeze_backbone=freeze_dino,
        )

        self.context_dim = context_dim

    def forward(
        self,
        condition: torch.Tensor,
        vae_latent: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Extract both VAE latent and DINOv2 features.

        Args:
            condition: Raw condition image (B, 3, H, W)
            vae_latent: Optional pre-computed VAE latent

        Returns:
            Dictionary with 'context' for cross-attention
            and optionally 'vae_latent' for concat
        """
        # DINOv2 features for cross-attention
        context = self.dino_encoder(condition)

        result = {
            'context': context,  # (B, num_tokens, context_dim)
        }

        if vae_latent is not None:
            result['vae_latent'] = vae_latent

        return result
