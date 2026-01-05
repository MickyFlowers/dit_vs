#!/bin/bash
# VAE Training Script
# Usage: ./scripts/run_vae.sh [extra args]
# Example: ./scripts/run_vae.sh training.epochs=200

cd "$(dirname "$0")/.."
mkdir -p logs

nohup torchrun --nproc_per_node=2 scripts/train_vae.py "$@" > logs/vae_train.log 2>&1 &

echo "VAE training started, PID: $!"
echo "View logs: tail -f logs/vae_train.log"
