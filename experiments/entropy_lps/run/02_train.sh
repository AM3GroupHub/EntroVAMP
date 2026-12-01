#!/usr/bin/env bash
# Train, one run per configs/train_*.yaml. A retrained model's state labels are permuted (or
# partitioned differently): compare its entropy, or align labels with the Hungarian
# assignment first. One config ships, train_alpha_Li_300K.yaml (alpha, Li, 300 K, K = 4), the
# example to copy.
#
# Needs ENTROVAMP_DATA at the tree holding Data/LPS_ISOEXP/; runs from the repository root, so
# runs land in <repository>/checkpoints/li3ps4/<run>/. Cost: each training is a GPU job.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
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
shopt -s nullglob
configs=("$HERE"/configs/train_*.yaml)
if [ ${#configs[@]} -eq 0 ]; then
    echo "no train configs here; see this script's header"
    exit 0
fi
echo "${#configs[@]} train config(s)"
for cfg in "${configs[@]}"; do
    echo "== $(basename "$cfg")"
    python -m entrovamp.cli train -c "$cfg"
done
echo
echo "Trained. To analyse a retrained run: encode it into its run folder (the commands"
echo "are in checkpoints/README.md, \"From a retrained model to an entropy\"), or run"
echo "run/reproduce.sh, whose run/04_diagnose.sh says whether its states are usable."
