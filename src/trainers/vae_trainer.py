"""
VAE Trainer for image reconstruction.
"""

from pathlib import Path
from datetime import datetime
from typing import Dict

import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler
from torch.cuda.amp import GradScaler
try:
    from torch.amp import autocast
except ImportError:
    from torch.cuda.amp import autocast
from omegaconf import DictConfig, OmegaConf
from tqdm import tqdm
import wandb

from src.models.vae import LightweightVAE
from src.data.dataset import Seg2ImgDataset
from .base import BaseTrainer


class VAETrainer(BaseTrainer):
    """Trainer for VAE model."""

    @property
    def task_name(self) -> str:
        return "vae"

    def __init__(self, cfg: DictConfig, rank=0, local_rank=0, world_size=1):
        super().__init__(cfg, rank, local_rank, world_size)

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

        # Setup data
        self._setup_data()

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

    def _setup_data(self):
        """Setup data loaders."""
        cfg = self.cfg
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
            }
        })

        train_dataset = Seg2ImgDataset(data_config, split="train", transform=False)
        val_dataset = Seg2ImgDataset(data_config, split="val", transform=False)

        if self.world_size > 1:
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

    def train_epoch(self) -> Dict[str, float]:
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

            if torch.isnan(loss) or torch.isinf(loss):
                continue

            self.optimizer.zero_grad()
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                grad_norm = nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                if not (torch.isnan(grad_norm) or torch.isinf(grad_norm)):
                    self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

            self.scheduler.step()
            self.global_step += 1

            total_loss += metrics['loss']
            total_recon += metrics['recon_loss']
            total_kl += metrics['kl_loss']
            num_batches += 1

            pbar.set_postfix({'loss': f"{metrics['loss']:.4f}", 'recon': f"{metrics['recon_loss']:.4f}"})

            if self.use_wandb and self.global_step % self.cfg.training.log_every == 0:
                wandb.log({
                    'train/loss': metrics['loss'],
                    'train/recon_loss': metrics['recon_loss'],
                    'train/kl_loss': metrics['kl_loss'],
                    'train/lr': self.scheduler.get_last_lr()[0],
                }, step=self.global_step)

        return {
            'loss': total_loss / max(num_batches, 1),
            'recon_loss': total_recon / max(num_batches, 1),
            'kl_loss': total_kl / max(num_batches, 1),
        }

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()

        total_loss = 0
        total_recon = 0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validation", disable=not self.is_main):
            image = batch["image"].to(self.device)
            outputs = self.model_module(image, latent_noise_std=0)
            loss, metrics = self.model_module.compute_loss(
                image, outputs['recon'], outputs['mean'], outputs['logvar'],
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
    def generate_samples(self, num_samples=4):
        """Save sample reconstructions."""
        self.model.eval()

        batch = next(iter(self.val_loader))
        image = batch["image"][:num_samples].to(self.device)
        outputs = self.model_module(image, latent_noise_std=0)
        recon = outputs['recon']

        def to_image(t):
            return ((t + 1) / 2).clamp(0, 1)

        if self.use_wandb:
            images = []
            for i in range(num_samples):
                orig = to_image(image[i]).permute(1, 2, 0).cpu().numpy()
                rec = to_image(recon[i]).permute(1, 2, 0).cpu().numpy()
                images.extend([
                    wandb.Image(orig, caption=f"Original {i}"),
                    wandb.Image(rec, caption=f"Recon {i}"),
                ])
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

        dataset_name = Path(self.cfg.data.data_dir).name
        date_str = datetime.now().strftime("%Y%m%d")

        if filename in ["best.pt", "final.pt"]:
            checkpoint_name = f"vae_{dataset_name}_{date_str}_{filename}"
        else:
            checkpoint_name = filename

        path = self.output_dir / "checkpoints" / checkpoint_name
        vae_cfg = self.cfg.vae

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'state_dict': self.model_module.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': {
                'latent_channels': vae_cfg.latent_channels,
                'base_channels': vae_cfg.base_channels,
                'channel_mult': list(vae_cfg.channel_mult),
                'num_res_blocks': vae_cfg.num_res_blocks,
                'use_attention': vae_cfg.use_attention,
                'downsample_factor': self.model_module.downsample_factor,
            },
        }

        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)
        self.model_module.load_state_dict(checkpoint['state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"Resumed from epoch {self.epoch}")

    def train(self):
        cfg = self.cfg
        self.log(f"\nStarting VAE training")
        self.log(f"  Epochs: {cfg.training.epochs}")
        self.log(f"  Batch size: {cfg.training.batch_size} x {self.world_size} GPUs")
        self.log(f"  Output: {self.output_dir}\n")

        for epoch in range(self.epoch, cfg.training.epochs):
            self.epoch = epoch
            train_metrics = self.train_epoch()

            self.log(f"Epoch {epoch}: loss={train_metrics['loss']:.4f}, recon={train_metrics['recon_loss']:.4f}")

            if (epoch + 1) % cfg.training.val_every == 0:
                val_metrics = self.validate()
                self.log(f"  Val: loss={val_metrics['val_loss']:.4f}, recon={val_metrics['val_recon_loss']:.4f}")

                if self.use_wandb:
                    wandb.log(val_metrics, step=self.global_step)

                if self.is_main:
                    if val_metrics['val_loss'] < self.best_val_loss:
                        self.best_val_loss = val_metrics['val_loss']
                        self.save_checkpoint("best.pt")
                    self.generate_samples()

            if (epoch + 1) % cfg.training.save_every == 0 and self.is_main:
                self.save_checkpoint(f"epoch_{epoch + 1}.pt")

        if self.is_main:
            self.save_checkpoint("final.pt")
            print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")

            if self.use_wandb:
                wandb.finish()
