"""
Flow Matching Trainer for conditional image generation.
"""

from pathlib import Path
from datetime import datetime
from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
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

from src.models.vae import LightweightVAE, VAEWrapper
from src.models.flow_matching import FlowMatchingUNet, FlowMatchingScheduler
from src.models.condition_encoder import DINOv2CrossAttentionEncoder
from src.models.ema import EMAModel
from src.data.dataset import Seg2ImgDataset
from .base import BaseTrainer


class FlowMatchingTrainer(BaseTrainer):
    """Trainer for Flow Matching model."""

    @property
    def task_name(self) -> str:
        return "flow"

    def __init__(self, cfg: DictConfig, rank=0, local_rank=0, world_size=1):
        super().__init__(cfg, rank, local_rank, world_size)

        # Load VAE
        self.vae = self._load_vae()
        self.vae.eval()
        self.vae.requires_grad_(False)

        self.log(f"VAE loaded: {cfg.vae.type}")
        self.log(f"  Downsample factor: {self.vae.downsample_factor}x")
        self.log(f"  Latent channels: {self.vae.latent_channels}")

        # Create Flow Matching model
        flow_cfg = cfg.flow

        # Check if DINOv2 conditioning is enabled
        self.use_dino_condition = flow_cfg.get('use_dino_condition', False)
        dino_cfg = flow_cfg.get('dino', {})

        if self.use_dino_condition:
            # Load DINOv2 encoder
            dino_model = dino_cfg.get('model_name', 'dinov2_vitb14')
            dino_context_dim = dino_cfg.get('context_dim', 768)
            freeze_dino = dino_cfg.get('freeze_backbone', True)

            self.dino_encoder = DINOv2CrossAttentionEncoder(
                model_name=dino_model,
                context_dim=dino_context_dim,
                freeze_backbone=freeze_dino,
            ).to(self.device)

            if freeze_dino:
                self.dino_encoder.eval()

            self.log(f"DINOv2 encoder loaded: {dino_model}")
            self.log(f"  Context dim: {dino_context_dim}")
            self.log(f"  Frozen: {freeze_dino}")

            # Get cross-attention levels
            cross_attn_levels = tuple(flow_cfg.get('cross_attn_levels', flow_cfg.attention_levels))
        else:
            self.dino_encoder = None
            dino_context_dim = 768
            cross_attn_levels = None

        self.model = FlowMatchingUNet(
            in_channels=self.vae.latent_channels,
            out_channels=self.vae.latent_channels,
            base_channels=flow_cfg.base_channels,
            channel_mult=tuple(flow_cfg.channel_mult),
            num_res_blocks=flow_cfg.num_res_blocks,
            attention_levels=tuple(flow_cfg.attention_levels),
            condition_channels=self.vae.latent_channels,
            dropout=flow_cfg.dropout,
            # DINOv2 conditioning
            use_dino_condition=self.use_dino_condition,
            dino_context_dim=dino_context_dim,
            cross_attn_levels=cross_attn_levels,
        ).to(self.device)

        if self.is_main:
            num_params = sum(p.numel() for p in self.model.parameters())
            print(f"Flow Matching UNet parameters: {num_params / 1e6:.2f}M")

        # Wrap with DDP
        if world_size > 1:
            self.model = DDP(self.model, device_ids=[local_rank])
            self.model_module = self.model.module
        else:
            self.model_module = self.model

        # EMA
        self.ema = EMAModel(
            self.model_module,
            decay=flow_cfg.ema_decay,
            update_after_step=flow_cfg.ema_start_step,
        )
        self.ema.to(self.device)

        # Flow Matching scheduler
        self.scheduler = FlowMatchingScheduler(
            num_steps=flow_cfg.num_inference_steps,
        )

        # Latent scaling (optional, for better training)
        self.latent_scale = cfg.flow.get('latent_scale', 1.0)
        if self.latent_scale != 1.0:
            self.log(f"  Latent scale: {self.latent_scale}")

        # Setup data
        self._setup_data()

        # Optimizer
        train_cfg = cfg.training
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=train_cfg.lr,
            weight_decay=train_cfg.weight_decay,
            betas=(0.9, 0.999),
        )

        # LR Scheduler
        total_steps = len(self.train_loader) * train_cfg.epochs
        self.lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer,
            T_max=total_steps,
            eta_min=train_cfg.scheduler.min_lr,
        )

        # Mixed precision
        self.scaler = GradScaler() if cfg.hardware.mixed_precision else None
        self.use_amp = cfg.hardware.mixed_precision

        # Resume
        if train_cfg.resume:
            self.load_checkpoint(train_cfg.resume)

        # WandB
        self.use_wandb = cfg.wandb.enabled and self.is_main
        if self.use_wandb:
            wandb.init(
                project=cfg.wandb.project,
                entity=cfg.wandb.entity,
                name=f"flow_{flow_cfg.base_channels}ch",
                config=OmegaConf.to_container(cfg, resolve=True),
            )

    def _load_vae(self):
        """Load VAE model."""
        vae_cfg = self.cfg.vae

        if vae_cfg.type == "lightweight":
            if vae_cfg.checkpoint is None:
                raise ValueError("vae.checkpoint is required.")

            checkpoint = torch.load(vae_cfg.checkpoint, map_location='cpu')
            ckpt_config = checkpoint.get('config', checkpoint.get('args', {}))

            channel_mult = ckpt_config.get('channel_mult', vae_cfg.channel_mult)
            if isinstance(channel_mult, str):
                channel_mult = tuple(int(x) for x in channel_mult.split(','))
            else:
                channel_mult = tuple(channel_mult)

            num_levels = len(channel_mult)
            default_attention_levels = (num_levels - 1,) if num_levels > 0 else ()

            vae = LightweightVAE(
                in_channels=3,
                latent_channels=ckpt_config.get('latent_channels', vae_cfg.latent_channels),
                base_channels=ckpt_config.get('base_channels', vae_cfg.base_channels),
                channel_mult=channel_mult,
                num_res_blocks=ckpt_config.get('num_res_blocks', vae_cfg.num_res_blocks),
                use_attention=ckpt_config.get('use_attention', vae_cfg.use_attention),
                attention_levels=ckpt_config.get('attention_levels', default_attention_levels),
            )
            state_dict_key = 'state_dict' if 'state_dict' in checkpoint else 'model_state_dict'
            vae.load_state_dict(checkpoint[state_dict_key])
            vae = vae.to(self.device)
        else:
            vae = VAEWrapper(pretrained_path="stabilityai/sd-vae-ft-mse").to(self.device)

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

        self.log(f"Train samples: {len(train_dataset)}")
        self.log(f"Val samples: {len(val_dataset)}")

    @torch.no_grad()
    def encode_batch(self, images, conditions):
        """Encode images and conditions to latent space."""
        if isinstance(self.vae, LightweightVAE):
            image_latent = self.vae.encode(images, sample=False)
            cond_latent = self.vae.encode(conditions, sample=False)
        else:
            image_latent = self.vae.encode(images)
            cond_latent = self.vae.encode(conditions)

        # Apply latent scaling
        if self.latent_scale != 1.0:
            image_latent = image_latent * self.latent_scale
            cond_latent = cond_latent * self.latent_scale

        return image_latent, cond_latent

    @torch.no_grad()
    def encode_dino_condition(self, conditions):
        """
        Encode conditions using DINOv2 for cross-attention.

        Args:
            conditions: Raw condition images (B, 3, H, W) in [-1, 1]

        Returns:
            DINOv2 context features (B, num_tokens, context_dim)
        """
        if self.dino_encoder is None:
            return None

        return self.dino_encoder(conditions)

    @torch.no_grad()
    def decode_latent(self, latent):
        """Decode latent to image space."""
        if self.latent_scale != 1.0:
            latent = latent / self.latent_scale

        if isinstance(self.vae, LightweightVAE):
            return self.vae.decode(latent)
        else:
            return self.vae.decode(latent)

    def train_epoch(self) -> Dict[str, float]:
        self.model.train()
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
                with torch.no_grad():
                    # Encode with VAE
                    latent, cond_latent = self.encode_batch(image, condition)

                    # Encode with DINOv2 if enabled
                    dino_context = self.encode_dino_condition(condition)

                # Get flow matching training tuple
                x_t, t, target_velocity = self.scheduler.get_train_tuple(latent)

                # Predict velocity (with optional DINOv2 context)
                pred_velocity = self.model_module(x_t, t, cond_latent, dino_context=dino_context)

                # Loss: MSE on velocity
                loss = F.mse_loss(pred_velocity, target_velocity)

            self.optimizer.zero_grad()
            if self.scaler:
                self.scaler.scale(loss).backward()
                self.scaler.unscale_(self.optimizer)
                nn.utils.clip_grad_norm_(self.model.parameters(), train_cfg.grad_clip)
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), train_cfg.grad_clip)
                self.optimizer.step()

            self.lr_scheduler.step()
            self.global_step += 1
            self.ema.update(self.model_module)

            total_loss += loss.item()
            num_batches += 1

            pbar.set_postfix({'loss': f"{loss.item():.4f}"})

            if self.use_wandb and self.global_step % train_cfg.log_every == 0:
                wandb.log({
                    'train/loss': loss.item(),
                    'train/lr': self.lr_scheduler.get_last_lr()[0],
                }, step=self.global_step)

        return {'loss': total_loss / num_batches}

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()

        total_loss = 0
        total_ema_loss = 0
        num_batches = 0

        # EMA evaluation
        self.ema.apply_shadow(self.model_module)

        for batch in tqdm(self.val_loader, desc="Validation (EMA)", disable=not self.is_main):
            image = batch["image"].to(self.device)
            condition = batch["condition"].to(self.device)

            latent, cond_latent = self.encode_batch(image, condition)
            dino_context = self.encode_dino_condition(condition)
            x_t, t, target_velocity = self.scheduler.get_train_tuple(latent)

            pred_velocity = self.model_module(x_t, t, cond_latent, dino_context=dino_context)
            loss = F.mse_loss(pred_velocity, target_velocity)

            total_ema_loss += loss.item()
            num_batches += 1

        self.ema.restore(self.model_module)

        # Original model evaluation
        total_loss = 0
        num_batches_orig = 0

        for batch in self.val_loader:
            image = batch["image"].to(self.device)
            condition = batch["condition"].to(self.device)

            latent, cond_latent = self.encode_batch(image, condition)
            dino_context = self.encode_dino_condition(condition)
            x_t, t, target_velocity = self.scheduler.get_train_tuple(latent)

            pred_velocity = self.model_module(x_t, t, cond_latent, dino_context=dino_context)
            loss = F.mse_loss(pred_velocity, target_velocity)

            total_loss += loss.item()
            num_batches_orig += 1

        return {
            'val_loss': total_loss / num_batches_orig,
            'val_ema_loss': total_ema_loss / num_batches,
        }

    @torch.no_grad()
    def generate_samples(self, num_samples=4):
        """Generate samples for visualization."""
        self.model.eval()
        flow_cfg = self.cfg.flow

        self.ema.apply_shadow(self.model_module)

        batch = next(iter(self.val_loader))
        image = batch["image"][:num_samples].to(self.device)
        condition = batch["condition"][:num_samples].to(self.device)

        # Encode condition with VAE
        if isinstance(self.vae, LightweightVAE):
            cond_latent = self.vae.encode(condition, sample=False)
            target_latent = self.vae.encode(image, sample=False)
        else:
            cond_latent = self.vae.encode(condition)
            target_latent = self.vae.encode(image)

        if self.latent_scale != 1.0:
            cond_latent = cond_latent * self.latent_scale

        # Encode condition with DINOv2 if enabled
        dino_context = self.encode_dino_condition(condition)

        # Sample
        latent_shape = (num_samples, self.vae.latent_channels,
                       cond_latent.shape[2], cond_latent.shape[3])

        generated_latent = self.scheduler.sample(
            self.model_module, latent_shape, cond_latent,
            self.device, num_steps=flow_cfg.num_inference_steps,
            dino_context=dino_context,
        )

        # Decode
        if self.latent_scale != 1.0:
            generated_latent = generated_latent / self.latent_scale

        if isinstance(self.vae, LightweightVAE):
            generated = self.vae.decode(generated_latent)
            target_recon = self.vae.decode(target_latent)
        else:
            generated = self.vae.decode(generated_latent)
            target_recon = self.vae.decode(target_latent)

        self.ema.restore(self.model_module)

        # Log images
        def to_image(t):
            return ((t + 1) / 2).clamp(0, 1)

        target_h, target_w = image.shape[2], image.shape[3]

        if self.use_wandb:
            import cv2
            images = []
            for i in range(num_samples):
                cond_img = to_image(condition[i]).permute(1, 2, 0).cpu().numpy()
                tgt_img = to_image(image[i]).permute(1, 2, 0).cpu().numpy()
                gen_img = to_image(generated[i]).permute(1, 2, 0).cpu().numpy()

                if gen_img.shape[:2] != (target_h, target_w):
                    gen_img = cv2.resize(gen_img, (target_w, target_h))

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

        if gen_img.shape[:2] != (target_h, target_w):
            gen_img = cv2.resize(gen_img, (target_w, target_h))

        combined = np.concatenate([cond_img, tgt_img, gen_img], axis=1)
        combined = (combined * 255).astype(np.uint8)
        combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)

        save_path = self.output_dir / "samples" / f"epoch_{self.epoch}.png"
        cv2.imwrite(str(save_path), combined)

    def save_checkpoint(self, filename="checkpoint.pt"):
        if not self.is_main:
            return

        dataset_name = Path(self.cfg.data.data_dir).name
        date_str = datetime.now().strftime("%Y%m%d")

        if filename in ["best.pt", "final.pt"]:
            checkpoint_name = f"flow_{dataset_name}_{date_str}_{filename}"
        else:
            checkpoint_name = filename

        path = self.output_dir / "checkpoints" / checkpoint_name
        flow_cfg = self.cfg.flow

        # Build flow config
        flow_config = {
            'in_channels': self.vae.latent_channels,
            'out_channels': self.vae.latent_channels,
            'base_channels': flow_cfg.base_channels,
            'channel_mult': list(flow_cfg.channel_mult),
            'num_res_blocks': flow_cfg.num_res_blocks,
            'attention_levels': list(flow_cfg.attention_levels),
            'condition_channels': self.vae.latent_channels,
            'latent_scale': self.latent_scale,
            'use_dino_condition': self.use_dino_condition,
        }

        # Add DINOv2 config if enabled
        if self.use_dino_condition:
            dino_cfg = flow_cfg.get('dino', {})
            flow_config['dino'] = {
                'model_name': dino_cfg.get('model_name', 'dinov2_vitb14'),
                'context_dim': dino_cfg.get('context_dim', 768),
                'freeze_backbone': dino_cfg.get('freeze_backbone', True),
            }
            flow_config['cross_attn_levels'] = list(flow_cfg.get('cross_attn_levels', flow_cfg.attention_levels))

        checkpoint = {
            'epoch': self.epoch,
            'global_step': self.global_step,
            'model_state_dict': self.model_module.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.lr_scheduler.state_dict(),
            'ema_state_dict': self.ema.state_dict(),
            'best_val_loss': self.best_val_loss,
            'config': OmegaConf.to_container(self.cfg, resolve=True),
            'flow_config': flow_config,
        }

        # Save DINOv2 encoder state if not frozen
        if self.dino_encoder is not None:
            dino_cfg = flow_cfg.get('dino', {})
            if not dino_cfg.get('freeze_backbone', True):
                checkpoint['dino_encoder_state_dict'] = self.dino_encoder.state_dict()

        if self.scaler:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        torch.save(checkpoint, path)
        print(f"Saved checkpoint to {path}")

    def load_checkpoint(self, path):
        checkpoint = torch.load(path, map_location=self.device)

        self.model_module.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.lr_scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.ema.load_state_dict(checkpoint['ema_state_dict'])
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))

        if self.scaler and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        print(f"Resumed from epoch {self.epoch}")

    def train(self):
        train_cfg = self.cfg.training

        self.log(f"\nStarting Flow Matching training")
        self.log(f"  Epochs: {train_cfg.epochs}")
        self.log(f"  Batch size: {train_cfg.batch_size} x {self.world_size} GPUs")
        self.log(f"  Output: {self.output_dir}\n")

        for epoch in range(self.epoch, train_cfg.epochs):
            self.epoch = epoch
            train_metrics = self.train_epoch()

            self.log(f"Epoch {epoch}: loss={train_metrics['loss']:.4f}")

            if (epoch + 1) % train_cfg.val_every == 0:
                val_metrics = self.validate()
                self.log(f"  Val loss: {val_metrics['val_loss']:.4f}, EMA loss: {val_metrics['val_ema_loss']:.4f}")

                if self.use_wandb:
                    wandb.log(val_metrics, step=self.global_step)

                if self.is_main:
                    if val_metrics['val_ema_loss'] < self.best_val_loss:
                        self.best_val_loss = val_metrics['val_ema_loss']
                        self.save_checkpoint("best.pt")
                    self.generate_samples(train_cfg.num_val_samples)

            if (epoch + 1) % train_cfg.save_every == 0 and self.is_main:
                self.save_checkpoint(f"epoch_{epoch + 1}.pt")

        if self.is_main:
            self.save_checkpoint("final.pt")
            print(f"\nTraining complete. Best val loss: {self.best_val_loss:.4f}")

            if self.use_wandb:
                wandb.finish()
