#!/usr/bin/env bash
# Step 2: encode the trajectory with step 1's model -> per-atom state probabilities,
# _work/run/encode_cache/encode_<key>.npz; this also creates the run folder's entropy/ and
# diagnose/, where steps 3 and 4 write.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
need 01_train

CKPT="$(cat "$WORK/best_checkpoint.txt")"
logged 02_encode "$PY" -m entrovamp.cli encode -c configs/encode.yaml --set "checkpoint=$CKPT"
echo "02 encode:   state probabilities _work/run/encode_cache/$(basename "$(tail -n 1 "$WORK/logs/02_encode.out")")"
