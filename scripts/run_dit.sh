#!/bin/bash
# DiT Training Script
# Usage: ./scripts/run_dit.sh [extra args]
# Example: ./scripts/run_dit.sh data.data_dir=data/lmdb vae.checkpoint=outputs/vae/best.pt

cd "$(dirname "$0")/.."
mkdir -p logs

nohup torchrun --nproc_per_node=2 scripts/train_dit.py "$@" > logs/dit_train.log 2>&1 &

echo "DiT training started, PID: $!"
echo "View logs: tail -f logs/dit_train.log"
