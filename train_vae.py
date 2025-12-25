#!/usr/bin/env python3
"""
VAE训练脚本 (阶段1)

训练自定义LightweightVAE用于单场景过拟合。
训练完成后，使用 train_dit.py 进行扩散模型训练。

Usage:
    # 基础训练
    python train_vae.py data.data_dir=data/lmdb

    # 自定义参数
    python train_vae.py data.data_dir=data/lmdb \\
        training.epochs=100 \\
        training.batch_size=16 \\
        vae.latent_noise_std=0.1

    # 多GPU训练
    torchrun --nproc_per_node=4 train_vae.py data.data_dir=data/lmdb
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import GradScaler
try:
    from torch.amp import autocast
except ImportError:
    from torch.cuda.amp import autocast
from tqdm import tqdm
import wandb

from src.models.vae import LightweightVAE
from src.data.dataset import Seg2ImgDataset


def setup_distributed():
    """Setup distributed training if available."""
    if "RANK" in os.environ:
        rank = int(os.environ["RANK"])
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        dist.init_process_group("nccl", rank=rank, world_size=world_size)
        torch.cuda.set_device(local_rank)
        return rank, local_rank, world_size
    return 0, 0, 1


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


class VAETrainer:
    def __init__(self, cfg: DictConfig, rank=0, local_rank=0, world_size=1):
        self.cfg = cfg
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.is_main = rank == 0

        self.device = torch.device(f"cuda:{local_rank}")

        # Create output directory
        self.output_dir = Path(cfg.experiment.output_dir) / "vae"
        if self.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "checkpoints").mkdir(exist_ok=True)
            (self.output_dir / "samples").mkdir(exist_ok=True)

        # Create model
        vae_cfg = cfg.vae
        self.model = LightweightVAE(
            in_channels=3,
            latent_channels=vae_cfg.latent_channels,
            base_channels=vae_cfg.base_channels,
            channel_mult=tuple(vae_cfg.channel_mult),
            num_res_blocks=vae_cfg.num_res_blocks,
            use_attention=vae_cfg.use_attention,
            attention_levels=(len(vae_cfg.channel_mult) - 1,),
        ).to(self.device)

        if self.is_main:
            num_params = sum(p.numel() for p in self.model.parameters())
            print(f"VAE parameters: {num_params / 1e6:.2f}M")
            print(f"Downsample factor: {self.model.downsample_factor}x")
            print(f"Latent channels: {self.model.latent_channels}")

        # Wrap with DDP
        if world_size > 1:
            self.model = DDP(self.model, device_ids=[local_rank])
            self.model_module = self.model.module
        else:
            self.model_module = self.model

        # Create dataset
        data_cfg = cfg.data
        data_config = OmegaConf.create({
            'dataset': {
                'lmdb_dir': data_cfg.data_dir,
                'data_dir': data_cfg.data_dir,
                'train_height': data_cfg.image_height,
                'train_width': data_cfg.image_width,
                'train_ratio': data_cfg.train_ratio,
                'val_ratio': data_cfg.val_ratio,
            },
            'mask_augmentation': {'enabled': False},
            'image_augmentation': {'enabled': False},
            'dataloader': {
                'batch_size': cfg.training.batch_size,
                'num_workers': cfg.hardware.num_workers,
                'pin_memory': True,
                'persistent_workers': cfg.hardware.num_workers > 0,
                'prefetch_factor': 2 if cfg.hardware.num_workers > 0 else None,
            }
        })

        train_dataset = Seg2ImgDataset(data_config, split="train", transform=False)
        val_dataset = Seg2ImgDataset(data_config, split="val", transform=False)

        if world_size > 1:
            train_sampler = DistributedSampler(train_dataset, shuffle=True)
            val_sampler = DistributedSampler(val_dataset, shuffle=False)
        else:
            train_sampler = None
            val_sampler = None

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=cfg.training.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=cfg.hardware.num_workers,
            pin_memory=True,
            drop_last=True,
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=cfg.training.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=cfg.hardware.num_workers,
            pin_memory=True,
        )

        if self.is_main:
            print(f"Train samples: {len(train_dataset)}")
            print(f"Val samples: {len(val_dataset)}")

        # Optimizer
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=cfg.training.lr,
            weight_decay=cfg.training.weight_decay,
            betas=(0.9, 0.999),
        )

        # Scheduler
        total_steps = len(self.train_loader) * cfg.training.epochs
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=cfg.training.scheduler.min_lr,
        )

        # Mixed precision
        self.scaler = GradScaler() if cfg.hardware.mixed_precision else None
        self.use_amp = cfg.hardware.mixed_precision

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

        # Resume
        if cfg.training.resume:
            self.load_checkpoint(cfg.training.resume)

        # WandB
        self.use_wandb = cfg.wandb.enabled and self.is_main
        if self.use_wandb:
            wandb.init(
                project=cfg.wandb.project,
                entity=cfg.wandb.entity,
                name=f"vae_{cfg.vae.latent_channels}ch",
                config=OmegaConf.to_container(cfg, resolve=True),
            )

    def train_epoch(self):
        self.model.train()

        if self.world_size > 1:
            self.train_loader.sampler.set_epoch(self.epoch)

        total_loss = 0
        total_recon = 0
        total_kl = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}", disable=not self.is_main)

        for batch in pbar:
            image = batch["image"].to(self.device)

            with autocast("cuda", enabled=self.use_amp):
                outputs = self.model_module(image, latent_noise_std=self.cfg.vae.latent_noise_std)

                loss, metrics = self.model_module.compute_loss(
                    image,
                    outputs['recon'],
                    outputs['mean'],
                    outputs['logvar'],
                    kl_weight=self.cfg.vae.kl_weight,
                )

            # Backward
            self.optimizer.zero_grad()
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                self.optimizer.step()

            self.scheduler.step()
            self.global_step += 1

            # Accumulate metrics
            total_loss += metrics['loss']
            total_recon += metrics['recon_loss']
            total_kl += metrics['kl_loss']
            num_batches += 1

            pbar.set_postfix({
                'loss': f"{metrics['loss']:.4f}",
                'recon': f"{metrics['recon_loss']:.4f}",
            })

            # Log to WandB
            if self.use_wandb and self.global_step % self.cfg.training.log_every == 0:
                wandb.log({
                    'train/loss': metrics['loss'],
                    'train/recon_loss': metrics['recon_loss'],
                    'train/kl_loss': metrics['kl_loss'],
                    'train/lr': self.scheduler.get_last_lr()[0],
                }, step=self.global_step)

        return {
            'loss': total_loss / num_batches,
            'recon_loss': total_recon / num_batches,
            'kl_loss': total_kl / num_batches,
        }

    @torch.no_grad()
    def validate(self):
        self.model.eval()

        total_loss = 0
        total_recon = 0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validation", disable=not self.is_main):
            image = batch["image"].to(self.device)

            outputs = self.model_module(image, latent_noise_std=0)

            loss, metrics = self.model_module.compute_loss(
                image,
                outputs['recon'],
                outputs['mean'],
                outputs['logvar'],
                kl_weight=self.cfg.vae.kl_weight,
            )

            total_loss += metrics['loss']
            total_recon += metrics['recon_loss']
            num_batches += 1

        return {
            'val_loss': total_loss / num_batches,
            'val_recon_loss': total_recon / num_batches,
        }

    @torch.no_grad()
    def save_samples(self, num_samples=4):
        """Save sample reconstructions."""
        self.model.eval()

        batch = next(iter(self.val_loader))
        image = batch["image"][:num_samples].to(self.device)

        outputs = self.model_module(image, latent_noise_std=0)
        recon = outputs['recon']

        # Also test with noisy latent
        z_noisy = outputs['z'] + 0.1 * torch.randn_like(outputs['z'])
        recon_noisy = self.model_module.decode(z_noisy)

        # Convert to images
        def to_image(t):
            return ((t + 1) / 2).clamp(0, 1)

        images = []
        for i in range(num_samples):
            orig = to_image(image[i]).permute(1, 2, 0).cpu().numpy()
            rec = to_image(recon[i]).permute(1, 2, 0).cpu().numpy()
            rec_noisy = to_image(recon_noisy[i]).permute(1, 2, 0).cpu().numpy()

            if self.use_wandb:
                images.extend([
                    wandb.Image(orig, caption=f"Original {i}"),
                    wandb.Image(rec, caption=f"Recon {i}"),
                    wandb.Image(rec_noisy, caption=f"Recon Noisy {i}"),
                ])

        if self.use_wandb:
            wandb.log({"samples": images}, step=self.global_step)

        # Save locally
        import cv2
        import numpy as np
        save_path = self.output_dir / "samples" / f"epoch_{self.epoch}.png"

        orig_img = to_image(image[0]).permute(1, 2, 0).cpu().numpy()
        rec_img = to_image(recon[0]).permute(1, 2, 0).cpu().numpy()
        combined = np.concatenate([orig_img, rec_img], axis=1)
        combined = (combined * 255).astype(np.uint8)
        combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(save_path), combined)

    def save_checkpoint(self, filename="checkpoint.pt"):
        if not self.is_main:
            return

        path = self.output_dir / "checkpoints" / filename

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model_module.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': OmegaConf.to_container(self.cfg, resolve=True),
        }

        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

        # Also save model only (for inference)
        model_path = self.output_dir / "checkpoints" / "vae_model.pt"
        self.model_module.save(str(model_path))

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        self.model_module.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"Resumed from epoch {self.epoch}")

    def train(self):
        if self.is_main:
            print(f"\nStarting VAE training")
            print(f"  Epochs: {self.cfg.training.epochs}")
            print(f"  Batch size: {self.cfg.training.batch_size} x {self.world_size} GPUs")
            print(f"  Latent noise std: {self.cfg.vae.latent_noise_std}")
            print(f"  KL weight: {self.cfg.vae.kl_weight}")
            print()

        for epoch in range(self.epoch, self.cfg.training.epochs):
            self.epoch = epoch

            # Train
            train_metrics = self.train_epoch()

            if self.is_main:
                print(f"Epoch {epoch}: loss={train_metrics['loss']:.4f}, "
                      f"recon={train_metrics['recon_loss']:.4f}")

            # Validate
            if (epoch + 1) % self.cfg.training.val_every == 0:
                val_metrics = self.validate()

                if self.is_main:
                    print(f"  Val: loss={val_metrics['val_loss']:.4f}, "
                          f"recon={val_metrics['val_recon_loss']:.4f}")

                    if self.use_wandb:
                        wandb.log(val_metrics, step=self.global_step)

                    # Save best model
                    if val_metrics['val_loss'] < self.best_val_loss:
                        self.best_val_loss = val_metrics['val_loss']
                        self.save_checkpoint("best.pt")

                    # Save samples
                    self.save_samples()

            # Save checkpoint
            if (epoch + 1) % self.cfg.training.save_every == 0 and self.is_main:
                self.save_checkpoint(f"epoch_{epoch + 1}.pt")

        # Final save
        if self.is_main:
            self.save_checkpoint("final.pt")
            print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")
            print(f"Model saved to: {self.output_dir / 'checkpoints' / 'vae_model.pt'}")

            if self.use_wandb:
                wandb.finish()


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    # Print config
    if int(os.environ.get("RANK", 0)) == 0:
        print("=" * 60)
        print("VAE Training Configuration:")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60)

    rank, local_rank, world_size = setup_distributed()

    # Change to original working directory (Hydra changes cwd)
    os.chdir(hydra.utils.get_original_cwd())

    try:
        trainer = VAETrainer(cfg, rank, local_rank, world_size)
        trainer.train()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
