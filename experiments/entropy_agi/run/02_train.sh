#!/usr/bin/env bash
# Per-site training, one run per phase (configs/train_*.yaml). K_Ag = 5 / 5 / 4
# (alpha / cubic / hcp), K_I = 1; lag 30 frames = 300 fs. Writes
# <repository>/checkpoints/agi/<run>/.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# checkpoint_dir (checkpoints/agi) is relative to the current directory: the repository root
cd "$REPO"
# OWN_DATA=1: train on your own trajectories and record each run's selected checkpoint in
# _reproduce/runs/ for the later steps (scripts/own_data.sh); PHASES, TRAIN_SET as there
if [ "${OWN_DATA:-0}" = 1 ]; then
    PY=python
    # shellcheck source=../../../scripts/own_data.sh
    source "$(cd "$HERE/../.." && pwd)/scripts/own_data.sh"
    for cfg in "$HERE"/configs/train_*.yaml; do
        name="$(basename "$cfg" .yaml)"
        own_selected "${name#train_}" || continue
        echo "== $(basename "$cfg") (own data)"
        own_train "$cfg"
    done
    exit 0
fi
for cfg in "$HERE"/configs/train_*.yaml; do
    [ -e "$cfg" ] || { echo "no train configs yet; see 02_train.sh header"; exit 0; }
    echo "== $(basename "$cfg")"
    python -m entrovamp.cli train -c "$cfg"
done
