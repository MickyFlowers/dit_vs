#!/usr/bin/env python3
"""
DiT训练脚本 (阶段2)

使用训练好的VAE进行扩散模型训练。
请先运行 train_vae.py 训练VAE。

Usage:
    # 基础训练 (使用训练好的VAE)
    python train_dit.py data.data_dir=data/lmdb \
        vae.checkpoint=outputs/vae/checkpoints/vae_model.pt

    # 使用预训练SD VAE (不推荐用于过拟合场景)
    python train_dit.py data.data_dir=data/lmdb \
        vae.type=pretrained

    # 自定义参数
    python train_dit.py data.data_dir=data/lmdb \
        vae.checkpoint=outputs/vae/checkpoints/vae_model.pt \
        model=dit_base \
        training.epochs=1000

    # 多GPU训练
    torchrun --nproc_per_node=4 train_dit.py data.data_dir=data/lmdb \
        vae.checkpoint=outputs/vae/checkpoints/vae_model.pt
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

import hydra
from omegaconf import DictConfig, OmegaConf
import torch
import torch.nn as nn
import torch.nn.functional as F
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

from diffusers import DDPMScheduler, DDIMScheduler

from src.models.vae import LightweightVAE, VAEWrapper
from src.models.dit import DiT
from src.models.ema import EMAModel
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


class DiTTrainer:
    def __init__(self, cfg: DictConfig, rank=0, local_rank=0, world_size=1):
        self.cfg = cfg
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.is_main = rank == 0

        self.device = torch.device(f"cuda:{local_rank}")

        # Output directory
        self.output_dir = Path(cfg.experiment.output_dir) / "dit"
        if self.is_main:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            (self.output_dir / "checkpoints").mkdir(exist_ok=True)
            (self.output_dir / "samples").mkdir(exist_ok=True)

        # Load VAE
        self.vae = self._load_vae()
        self.vae.eval()
        self.vae.requires_grad_(False)

        if self.is_main:
            print(f"VAE loaded: {cfg.vae.type}")
            print(f"  Downsample factor: {self.vae.downsample_factor}x")
            print(f"  Latent channels: {self.vae.latent_channels}")

        # Get latent size
        data_cfg = cfg.data
        latent_h, latent_w = self.vae.get_latent_size((data_cfg.image_height, data_cfg.image_width))
        if self.is_main:
            print(f"  Latent size: {latent_h}x{latent_w}")

        # Create DiT
        model_cfg = cfg.model
        self.dit = DiT(
            in_channels=self.vae.latent_channels,
            out_channels=self.vae.latent_channels,
            hidden_size=model_cfg.hidden_size,
            depth=model_cfg.depth,
            num_heads=model_cfg.num_heads,
            mlp_ratio=model_cfg.mlp_ratio,
            patch_size=model_cfg.patch_size,
            condition_channels=self.vae.latent_channels,  # Condition is also latent
            condition_type=model_cfg.condition_type,  # cross_attention for better inpainting
            learn_sigma=False,
        ).to(self.device)

        if self.is_main:
            num_params = sum(p.numel() for p in self.dit.parameters())
            print(f"DiT parameters: {num_params / 1e6:.2f}M")

        # Wrap with DDP
        if world_size > 1:
            self.dit = DDP(self.dit, device_ids=[local_rank])
            self.dit_module = self.dit.module
        else:
            self.dit_module = self.dit

        # EMA
        self.ema = EMAModel(
            self.dit_module,
            decay=model_cfg.ema_decay,
            update_after_step=model_cfg.ema_start_step,
        )
        self.ema.to(self.device)

        # Noise scheduler
        self.noise_scheduler = DDPMScheduler(
            num_train_timesteps=model_cfg.num_train_timesteps,
            beta_schedule=model_cfg.beta_schedule,
            beta_start=model_cfg.beta_start,
            beta_end=model_cfg.beta_end,
            prediction_type=model_cfg.prediction_type,
        )

        # DDIM for inference
        self.inference_scheduler = DDIMScheduler(
            num_train_timesteps=model_cfg.num_train_timesteps,
            beta_schedule=model_cfg.beta_schedule,
            beta_start=model_cfg.beta_start,
            beta_end=model_cfg.beta_end,
            prediction_type=model_cfg.prediction_type,
        )

        # Dataset
        self._setup_data()

        # Optimizer
        train_cfg = cfg.training
        self.optimizer = torch.optim.AdamW(
            self.dit.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
            betas=(0.9, 0.999),
        )

        # Scheduler
        total_steps = len(self.train_loader) * train_cfg.epochs
        warmup_steps = min(1000, int(total_steps * train_cfg.scheduler.warmup_ratio))

        if train_cfg.scheduler.type == "onecycle":
            self.scheduler = torch.optim.lr_scheduler.OneCycleLR(
                self.optimizer,
                max_lr=train_cfg.lr,
                total_steps=total_steps,
                pct_start=warmup_steps / total_steps,
                anneal_strategy='cos',
            )
        else:  # cosine
            self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=total_steps,
                eta_min=train_cfg.scheduler.min_lr,
            )

        # Mixed precision
        self.scaler = GradScaler() if cfg.hardware.mixed_precision else None
        self.use_amp = cfg.hardware.mixed_precision

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

        # Resume
        if train_cfg.resume:
            self.load_checkpoint(train_cfg.resume)

        # WandB
        self.use_wandb = cfg.wandb.enabled and self.is_main
        if self.use_wandb:
            wandb.init(
                project=cfg.wandb.project,
                entity=cfg.wandb.entity,
                name=f"dit_d{model_cfg.depth}_h{model_cfg.hidden_size}",
                config=OmegaConf.to_container(cfg, resolve=True),
            )

    def _load_vae(self):
        """Load VAE model."""
        vae_cfg = self.cfg.vae

        if vae_cfg.type == "lightweight":
            if vae_cfg.checkpoint is None:
                raise ValueError("vae.checkpoint is required when vae.type=lightweight. "
                                 "Please train VAE first with train_vae.py or specify the checkpoint path.")

            checkpoint = torch.load(vae_cfg.checkpoint, map_location='cpu')

            # Load config from checkpoint or use current config
            ckpt_config = checkpoint.get('config', {})
            vae = LightweightVAE(
                in_channels=3,
                latent_channels=ckpt_config.get('latent_channels', vae_cfg.latent_channels),
                base_channels=ckpt_config.get('base_channels', vae_cfg.base_channels),
                channel_mult=tuple(ckpt_config.get('channel_mult', vae_cfg.channel_mult)),
                num_res_blocks=ckpt_config.get('num_res_blocks', vae_cfg.num_res_blocks),
                use_attention=ckpt_config.get('use_attention', vae_cfg.use_attention),
            )
            vae.load_state_dict(checkpoint['state_dict'])
            vae = vae.to(self.device)

        else:  # pretrained
            vae = VAEWrapper(
                pretrained_path="stabilityai/sd-vae-ft-mse",
            ).to(self.device)

        return vae

    def _setup_data(self):
        """Setup data loaders."""
        data_cfg = self.cfg.data
        train_cfg = self.cfg.training

        data_config = OmegaConf.create({
            'dataset': {
                'lmdb_dir': data_cfg.data_dir,
                'data_dir': data_cfg.data_dir,
                'train_height': data_cfg.image_height,
                'train_width': data_cfg.image_width,
                'train_ratio': data_cfg.train_ratio,
                'val_ratio': data_cfg.val_ratio,
            },
            'mask_augmentation': OmegaConf.to_container(data_cfg.mask_augmentation, resolve=True),
            'image_augmentation': OmegaConf.to_container(data_cfg.image_augmentation, resolve=True),
            'dataloader': {
                'batch_size': train_cfg.batch_size,
                'num_workers': self.cfg.hardware.num_workers,
                'pin_memory': True,
                'persistent_workers': self.cfg.hardware.num_workers > 0,
                'prefetch_factor': 2 if self.cfg.hardware.num_workers > 0 else None,
            }
        })

        train_dataset = Seg2ImgDataset(data_config, split="train", transform=True)
        val_dataset = Seg2ImgDataset(data_config, split="val", transform=False)

        if self.world_size > 1:
            train_sampler = DistributedSampler(train_dataset, shuffle=True)
            val_sampler = DistributedSampler(val_dataset, shuffle=False)
        else:
            train_sampler = None
            val_sampler = None

        self.train_loader = DataLoader(
            train_dataset,
            batch_size=train_cfg.batch_size,
            shuffle=(train_sampler is None),
            sampler=train_sampler,
            num_workers=self.cfg.hardware.num_workers,
            pin_memory=True,
            drop_last=True,
        )

        self.val_loader = DataLoader(
            val_dataset,
            batch_size=train_cfg.batch_size,
            shuffle=False,
            sampler=val_sampler,
            num_workers=self.cfg.hardware.num_workers,
            pin_memory=True,
        )

        if self.is_main:
            print(f"Train samples: {len(train_dataset)}")
            print(f"Val samples: {len(val_dataset)}")

    @torch.no_grad()
    def encode_batch(self, images, conditions):
        """Encode images and conditions to latent space."""
        if isinstance(self.vae, LightweightVAE):
            image_latent = self.vae.encode(images, sample=False)
            cond_latent = self.vae.encode(conditions, sample=False)
        else:
            image_latent = self.vae.encode(images)
            cond_latent = self.vae.encode(conditions)

        return image_latent, cond_latent

    def train_epoch(self):
        self.dit.train()
        train_cfg = self.cfg.training

        if self.world_size > 1:
            self.train_loader.sampler.set_epoch(self.epoch)

        total_loss = 0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}", disable=not self.is_main)

        for batch in pbar:
            image = batch["image"].to(self.device)
            condition = batch["condition"].to(self.device)

            with autocast("cuda", enabled=self.use_amp):
                # Encode to latent space
                with torch.no_grad():
                    latent, cond_latent = self.encode_batch(image, condition)

                # Sample noise
                noise = torch.randn_like(latent)

                # Sample timesteps
                timesteps = torch.randint(
                    0, self.noise_scheduler.config.num_train_timesteps,
                    (latent.shape[0],), device=self.device, dtype=torch.long
                )

                # Add noise
                noisy_latent = self.noise_scheduler.add_noise(latent, noise, timesteps)

                # Predict noise
                if self.world_size > 1:
                    noise_pred = self.dit(noisy_latent, timesteps, cond_latent)
                else:
                    noise_pred = self.dit_module(noisy_latent, timesteps, cond_latent)

                # Loss
                loss = F.mse_loss(noise_pred, noise)

            # Backward
            self.optimizer.zero_grad()
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.dit.parameters(), train_cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(self.dit.parameters(), train_cfg.grad_clip)
                self.optimizer.step()

            self.scheduler.step()
            self.global_step += 1

            # EMA update
            self.ema.update(self.dit_module)

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

            # Log
            if self.use_wandb and self.global_step % train_cfg.log_every == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/lr': self.scheduler.get_last_lr()[0],
                }, step=self.global_step)

        return {'loss': total_loss / num_batches}

    @torch.no_grad()
    def validate(self):
        self.dit.eval()

        total_loss = 0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validation", disable=not self.is_main):
            image = batch["image"].to(self.device)
            condition = batch["condition"].to(self.device)

            latent, cond_latent = self.encode_batch(image, condition)
            noise = torch.randn_like(latent)
            timesteps = torch.randint(0, 1000, (latent.shape[0],), device=self.device, dtype=torch.long)
            noisy_latent = self.noise_scheduler.add_noise(latent, noise, timesteps)

            noise_pred = self.dit_module(noisy_latent, timesteps, cond_latent)
            loss = F.mse_loss(noise_pred, noise)

            total_loss += loss.item()
            num_batches += 1

        return {'val_loss': total_loss / num_batches}

    @torch.no_grad()
    def generate_samples(self, num_samples=4):
        """Generate samples for visualization."""
        self.dit.eval()
        data_cfg = self.cfg.data
        model_cfg = self.cfg.model

        # Use EMA weights
        self.ema.apply_shadow(self.dit_module)

        batch = next(iter(self.val_loader))
        image = batch["image"][:num_samples].to(self.device)
        condition = batch["condition"][:num_samples].to(self.device)

        # Encode condition
        if isinstance(self.vae, LightweightVAE):
            cond_latent = self.vae.encode(condition, sample=False)
        else:
            cond_latent = self.vae.encode(condition)

        # Get latent size
        latent_h, latent_w = self.vae.get_latent_size((data_cfg.image_height, data_cfg.image_width))

        # Initialize noise
        latent = torch.randn(
            num_samples, self.vae.latent_channels, latent_h, latent_w,
            device=self.device
        )

        # DDIM sampling
        self.inference_scheduler.set_timesteps(model_cfg.num_inference_steps, device=self.device)

        for t in tqdm(self.inference_scheduler.timesteps, desc="Sampling", disable=not self.is_main):
            timestep = t.expand(num_samples)
            noise_pred = self.dit_module(latent, timestep, cond_latent)
            latent = self.inference_scheduler.step(noise_pred, t, latent).prev_sample

        # Decode
        if isinstance(self.vae, LightweightVAE):
            generated = self.vae.decode(latent)
        else:
            generated = self.vae.decode(latent)

        # Restore original weights
        self.ema.restore(self.dit_module)

        # Log images
        def to_image(t):
            return ((t + 1) / 2).clamp(0, 1)

        if self.use_wandb:
            images = []
            for i in range(num_samples):
                cond_img = to_image(condition[i]).permute(1, 2, 0).cpu().numpy()
                tgt_img = to_image(image[i]).permute(1, 2, 0).cpu().numpy()
                gen_img = to_image(generated[i]).permute(1, 2, 0).cpu().numpy()

                images.extend([
                    wandb.Image(cond_img, caption=f"Condition {i}"),
                    wandb.Image(tgt_img, caption=f"Target {i}"),
                    wandb.Image(gen_img, caption=f"Generated {i}"),
                ])

            wandb.log({"samples": images}, step=self.global_step)

        # Save locally
        import cv2
        import numpy as np

        gen_img = to_image(generated[0]).permute(1, 2, 0).cpu().numpy()
        tgt_img = to_image(image[0]).permute(1, 2, 0).cpu().numpy()
        cond_img = to_image(condition[0]).permute(1, 2, 0).cpu().numpy()

        combined = np.concatenate([cond_img, tgt_img, gen_img], axis=1)
        combined = (combined * 255).astype(np.uint8)
        combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)

        save_path = self.output_dir / "samples" / f"epoch_{self.epoch}.png"
        cv2.imwrite(str(save_path), combined)

    def save_checkpoint(self, filename="checkpoint.pt"):
        if not self.is_main:
            return

        path = self.output_dir / "checkpoints" / filename
        model_cfg = self.cfg.model

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'dit_state_dict': self.dit_module.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'ema_state_dict': self.ema.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': OmegaConf.to_container(self.cfg, resolve=True),
            # Save model config for inference
            'dit_config': {
                'in_channels': self.vae.latent_channels,
                'out_channels': self.vae.latent_channels,
                'hidden_size': model_cfg.hidden_size,
                'depth': model_cfg.depth,
                'num_heads': model_cfg.num_heads,
                'patch_size': model_cfg.patch_size,
                'condition_channels': self.vae.latent_channels,
                'condition_type': model_cfg.condition_type,
            },
        }

        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        self.dit_module.load_state_dict(checkpoint['dit_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.ema.load_state_dict(checkpoint['ema_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"Resumed from epoch {self.epoch}")

    def train(self):
        train_cfg = self.cfg.training

        if self.is_main:
            print(f"\nStarting DiT training")
            print(f"  Epochs: {train_cfg.epochs}")
            print(f"  Batch size: {train_cfg.batch_size} x {self.world_size} GPUs")
            print()

        for epoch in range(self.epoch, train_cfg.epochs):
            self.epoch = epoch

            # Train
            train_metrics = self.train_epoch()

            if self.is_main:
                print(f"Epoch {epoch}: loss={train_metrics['loss']:.4f}")

            # Validate
            if (epoch + 1) % train_cfg.val_every == 0:
                val_metrics = self.validate()

                if self.is_main:
                    print(f"  Val loss: {val_metrics['val_loss']:.4f}")

                    if self.use_wandb:
                        wandb.log(val_metrics, step=self.global_step)

                    if val_metrics['val_loss'] < self.best_val_loss:
                        self.best_val_loss = val_metrics['val_loss']
                        self.save_checkpoint("best.pt")

                    self.generate_samples(train_cfg.num_val_samples)

            # Save checkpoint
            if (epoch + 1) % train_cfg.save_every == 0 and self.is_main:
                self.save_checkpoint(f"epoch_{epoch + 1}.pt")

        # Final save
        if self.is_main:
            self.save_checkpoint("final.pt")
            print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")

            if self.use_wandb:
                wandb.finish()


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    # Print config
    if int(os.environ.get("RANK", 0)) == 0:
        print("=" * 60)
        print("DiT Training Configuration:")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60)

    rank, local_rank, world_size = setup_distributed()

    # Change to original working directory (Hydra changes cwd)
    os.chdir(hydra.utils.get_original_cwd())

    try:
        trainer = DiTTrainer(cfg, rank, local_rank, world_size)
        trainer.train()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
