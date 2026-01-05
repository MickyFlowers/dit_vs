"""
检查 VAE latent 空间的统计特性

用于判断 VAE latent 是否需要 scaling，以及建议的 scaling factor。

Usage:
    python tools/check_vae_latent.py data.data_dir=data/lmdb vae.checkpoint=outputs/vae/checkpoints/vae_model.pt
"""

import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import numpy as np

from src.models.vae import LightweightVAE
from src.data.dataset import Seg2ImgDataset


def load_vae(cfg, device):
    """加载 VAE 模型"""
    vae_cfg = cfg.vae

    if vae_cfg.checkpoint is None:
        raise ValueError("vae.checkpoint is required.")

    checkpoint = torch.load(vae_cfg.checkpoint, map_location='cpu')
    ckpt_config = checkpoint.get('config', checkpoint.get('args', {}))

    channel_mult = ckpt_config.get('channel_mult', vae_cfg.get('channel_mult', [1, 2, 4]))
    if isinstance(channel_mult, str):
        channel_mult = tuple(int(x) for x in channel_mult.split(','))
    else:
        channel_mult = tuple(channel_mult)

    num_levels = len(channel_mult)
    default_attention_levels = (num_levels - 1,) if num_levels > 0 else ()

    vae = LightweightVAE(
        in_channels=3,
        latent_channels=ckpt_config.get('latent_channels', vae_cfg.get('latent_channels', 8)),
        base_channels=ckpt_config.get('base_channels', vae_cfg.get('base_channels', 64)),
        channel_mult=channel_mult,
        num_res_blocks=ckpt_config.get('num_res_blocks', vae_cfg.get('num_res_blocks', 2)),
        use_attention=ckpt_config.get('use_attention', vae_cfg.get('use_attention', True)),
        attention_levels=ckpt_config.get('attention_levels', default_attention_levels),
    )

    state_dict_key = 'state_dict' if 'state_dict' in checkpoint else 'model_state_dict'
    vae.load_state_dict(checkpoint[state_dict_key])
    vae = vae.to(device)
    vae.eval()

    return vae


def setup_dataloader(cfg):
    """设置数据加载器"""
    data_cfg = cfg.data

    data_config = OmegaConf.create({
        'dataset': {
            'lmdb_dir': data_cfg.data_dir,
            'data_dir': data_cfg.data_dir,
            'train_height': data_cfg.get('image_height', 256),
            'train_width': data_cfg.get('image_width', 256),
            'train_ratio': data_cfg.get('train_ratio', 0.9),
            'val_ratio': data_cfg.get('val_ratio', 0.1),
        },
        'mask_augmentation': {'enabled': False},
        'image_augmentation': {'enabled': False},
        'dataloader': {
            'batch_size': 16,
            'num_workers': 4,
        }
    })

    # 使用训练集来统计
    dataset = Seg2ImgDataset(data_config, split="train", transform=False)
    loader = DataLoader(
        dataset,
        batch_size=16,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    return loader, len(dataset)


@hydra.main(version_base=None, config_path="../configs", config_name="config_flow")
def main(cfg: DictConfig):
    print("=" * 60)
    print("VAE Latent Space Analysis")
    print("=" * 60)

    # 切换回原始工作目录
    os.chdir(hydra.utils.get_original_cwd())

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"VAE checkpoint: {cfg.vae.checkpoint}")
    print(f"Data directory: {cfg.data.data_dir}")
    print()

    # 加载 VAE
    print("Loading VAE...")
    vae = load_vae(cfg, device)
    print(f"  Latent channels: {vae.latent_channels}")
    print(f"  Downsample factor: {vae.downsample_factor}x")
    print()

    # 加载数据
    print("Loading data...")
    loader, num_samples = setup_dataloader(cfg)
    print(f"  Total samples: {num_samples}")
    print()

    # 统计 latent 分布
    print("Analyzing latent distribution...")

    all_image_latents = []
    all_cond_latents = []

    max_batches = min(100, len(loader))  # 最多使用100个batch

    with torch.no_grad():
        for i, batch in enumerate(tqdm(loader, total=max_batches, desc="Encoding")):
            if i >= max_batches:
                break

            image = batch["image"].to(device)
            condition = batch["condition"].to(device)

            # Encode (使用 mean，不采样)
            image_latent = vae.encode(image, sample=False)
            cond_latent = vae.encode(condition, sample=False)

            all_image_latents.append(image_latent.cpu())
            all_cond_latents.append(cond_latent.cpu())

    # 合并所有 latent
    image_latents = torch.cat(all_image_latents, dim=0)
    cond_latents = torch.cat(all_cond_latents, dim=0)

    print()
    print("=" * 60)
    print("IMAGE LATENT STATISTICS")
    print("=" * 60)
    print(f"Shape: {image_latents.shape}")
    print(f"Mean:  {image_latents.mean().item():.6f}")
    print(f"Std:   {image_latents.std().item():.6f}")
    print(f"Min:   {image_latents.min().item():.6f}")
    print(f"Max:   {image_latents.max().item():.6f}")

    # 每个通道的统计
    print("\nPer-channel statistics:")
    for c in range(image_latents.shape[1]):
        ch_data = image_latents[:, c]
        print(f"  Channel {c}: mean={ch_data.mean().item():7.4f}, std={ch_data.std().item():7.4f}")

    print()
    print("=" * 60)
    print("CONDITION LATENT STATISTICS")
    print("=" * 60)
    print(f"Shape: {cond_latents.shape}")
    print(f"Mean:  {cond_latents.mean().item():.6f}")
    print(f"Std:   {cond_latents.std().item():.6f}")
    print(f"Min:   {cond_latents.min().item():.6f}")
    print(f"Max:   {cond_latents.max().item():.6f}")

    print()
    print("=" * 60)
    print("FLOW MATCHING ANALYSIS")
    print("=" * 60)

    # 模拟 Flow Matching 的 velocity
    noise = torch.randn_like(image_latents)
    velocity = image_latents - noise

    print(f"Noise std:      {noise.std().item():.6f}")
    print(f"Velocity mean:  {velocity.mean().item():.6f}")
    print(f"Velocity std:   {velocity.std().item():.6f}")
    print(f"Velocity MSE (zero prediction): {(velocity**2).mean().item():.6f}")

    print()
    print("=" * 60)
    print("RECOMMENDATIONS")
    print("=" * 60)

    image_std = image_latents.std().item()

    if 0.8 <= image_std <= 1.2:
        print(f"[OK] Latent std ({image_std:.4f}) is close to 1.0")
        print("     No scaling needed for Flow Matching.")
        recommended_scale = 1.0
    elif image_std < 0.8:
        recommended_scale = 1.0 / image_std
        print(f"[WARNING] Latent std ({image_std:.4f}) is too small")
        print(f"     Recommended latent_scale: {recommended_scale:.4f}")
        print(f"     After scaling, std would be: {image_std * recommended_scale:.4f}")
    else:
        recommended_scale = 1.0 / image_std
        print(f"[WARNING] Latent std ({image_std:.4f}) is too large")
        print(f"     Recommended latent_scale: {recommended_scale:.4f}")
        print(f"     After scaling, std would be: {image_std * recommended_scale:.4f}")

    # 预期的 Flow Matching loss
    expected_initial_loss = (velocity**2).mean().item()
    expected_scaled_loss = ((image_latents * recommended_scale - noise)**2).mean().item()

    print()
    print(f"Expected initial Flow Matching loss (MSE): {expected_initial_loss:.4f}")
    print(f"Expected loss after scaling:              {expected_scaled_loss:.4f}")

    print()
    print("=" * 60)
    print("SUGGESTED CONFIG")
    print("=" * 60)
    print(f"""
# Add to config_flow.yaml under 'flow:' section:
flow:
  latent_scale: {recommended_scale:.4f}

# Or pass via command line:
# python train_flow.py flow.latent_scale={recommended_scale:.4f} ...
""")


if __name__ == "__main__":
    main()
