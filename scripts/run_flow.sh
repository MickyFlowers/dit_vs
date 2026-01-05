#!/bin/bash
# Flow Matching Training Script
# Usage: ./scripts/run_flow.sh [extra args]
# Example: ./scripts/run_flow.sh data.data_dir=data/lmdb vae.checkpoint=outputs/vae/best.pt

cd "$(dirname "$0")/.."
mkdir -p logs

nohup torchrun --nproc_per_node=2 scripts/train_flow.py "$@" > logs/flow_train.log 2>&1 &

echo "Flow Matching training started, PID: $!"
echo "View logs: tail -f logs/flow_train.log"
