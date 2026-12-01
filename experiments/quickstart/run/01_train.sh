#!/usr/bin/env bash
# Step 1: link the input trajectory into the data root and train a tiny model on CPU.
# Writes the run folder _work/checkpoints/agi/<run>/ (models/*.ckpt, training_config.yaml,
# train.log), linked as _work/run; _work/best_checkpoint.txt names the selected checkpoint.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

ln -sf "$INPUT_DUMP" "$ENTROVAMP_DATA/traj.dump"
logged 01_train "$PY" -m entrovamp.cli train -c configs/train.yaml
# the CLI prints the selected checkpoint's path as its last line
tail -n 1 "$WORK/logs/01_train.out" > "$WORK/best_checkpoint.txt"
# <run>/models/<ckpt> -> <run>
ln -sfn "$(cd "$(dirname "$(cat "$WORK/best_checkpoint.txt")")/.." && pwd -P)" "$WORK/run"
echo "01 train:    checkpoint $(cat "$WORK/best_checkpoint.txt")"
