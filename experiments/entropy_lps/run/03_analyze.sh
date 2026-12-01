#!/usr/bin/env bash
# S_config of each model run/02_train.sh and run/02_encode.sh made from your own trajectories,
# into _reproduce/entropy_<name>.json (scripts/own_data.sh; PHASES, ENTROPY_SET as there).
# m, the windows and the Li sieve setting are in ../system.yaml.
# Cost: a few minutes on one GPU, up to 30 GB of host memory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY=python
# shellcheck source=../../../scripts/own_data.sh
source "$HERE/../../scripts/own_data.sh"
for cfg in configs/train_*.yaml; do
    name="$(basename "$cfg" .yaml)"; name="${name#train_}"
    own_selected "$name" || continue
    echo "== $name (own data)"
    own_entropy "$name" "configs/entropy_$name.yaml"
done
