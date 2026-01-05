#!/usr/bin/env python3
"""
Flow Matching Training Script

Usage:
    python scripts/train_flow.py data.data_dir=data/lmdb vae.checkpoint=outputs/vae/best.pt
    torchrun --nproc_per_node=2 scripts/train_flow.py data.data_dir=data/lmdb vae.checkpoint=outputs/vae/best.pt
"""

import os
import sys

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, project_root)

import hydra
from omegaconf import DictConfig, OmegaConf

from src.trainers import FlowMatchingTrainer
from src.trainers.base import setup_distributed, cleanup_distributed


@hydra.main(version_base=None, config_path="../configs", config_name="config_flow")
def main(cfg: DictConfig):
    if int(os.environ.get("RANK", 0)) == 0:
        print("=" * 60)
        print("Flow Matching Training Configuration:")
        print("=" * 60)
        print(OmegaConf.to_yaml(cfg))
        print("=" * 60)

    rank, local_rank, world_size = setup_distributed()
    os.chdir(hydra.utils.get_original_cwd())

    try:
        trainer = FlowMatchingTrainer(cfg, rank, local_rank, world_size)
        trainer.train()
    finally:
        cleanup_distributed()


if __name__ == "__main__":
    main()
