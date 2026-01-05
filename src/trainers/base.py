"""
Base trainer class with common functionality.
"""

import os
from abc import ABC, abstractmethod
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, Optional

import torch
import torch.distributed as dist
from omegaconf import DictConfig, OmegaConf


class BaseTrainer(ABC):
    """Base class for all trainers."""

    def __init__(
        self,
        cfg: DictConfig,
        rank: int = 0,
        local_rank: int = 0,
        world_size: int = 1,
    ):
        self.cfg = cfg
        self.rank = rank
        self.local_rank = local_rank
        self.world_size = world_size
        self.is_main = rank == 0

        self.device = torch.device(f"cuda:{local_rank}")

        # Training state
        self.epoch = 0
        self.global_step = 0
        self.best_val_loss = float('inf')

        # Setup output directory
        self.output_dir = self._setup_output_dir()

        # Save config
        if self.is_main:
            self._save_config()

    @property
    @abstractmethod
    def task_name(self) -> str:
        """Return task name for output directory naming."""
        pass

    def _setup_output_dir(self) -> Path:
        """Setup output directory structure."""
        date_str = datetime.now().strftime("%Y%m%d_%H%M%S")
        dataset_name = Path(self.cfg.data.data_dir).name
        output_dir = Path("outputs") / f"{self.task_name}_{date_str}_{dataset_name}"

        if self.is_main:
            output_dir.mkdir(parents=True, exist_ok=True)
            (output_dir / "checkpoints").mkdir(exist_ok=True)
            (output_dir / "samples").mkdir(exist_ok=True)

        return output_dir

    def _save_config(self):
        """Save full config to output directory."""
        config_path = self.output_dir / "config.yaml"
        with open(config_path, "w") as f:
            f.write(OmegaConf.to_yaml(self.cfg, resolve=True))
        print(f"Config saved to {config_path}")

    @abstractmethod
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch. Returns metrics dict."""
        pass

    @abstractmethod
    def validate(self) -> Dict[str, float]:
        """Validate model. Returns metrics dict."""
        pass

    @abstractmethod
    def save_checkpoint(self, filename: str = "checkpoint.pt"):
        """Save checkpoint."""
        pass

    @abstractmethod
    def load_checkpoint(self, path: str):
        """Load checkpoint."""
        pass

    @abstractmethod
    def train(self):
        """Main training loop."""
        pass

    def log(self, msg: str):
        """Log message on main process only."""
        if self.is_main:
            print(msg)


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
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()
