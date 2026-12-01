#!/usr/bin/env bash
# Encode each model run/02_train.sh trained on your own trajectories (OWN_DATA=1): the state
# probabilities per atom and frame into its run folder's encode_cache/, and the positions of
# the same frames (the train config's data block) into _reproduce/traj/<name>.npz, for
# run/03_analyze.sh and run/04_diagnose.sh. The archived models come encoded: this is the
# own-data route's step (scripts/own_data.sh: the records, PHASES, ENCODE_SET).
#
# Needs ENTROVAMP_DATA at the tree holding your trajectories. Config: configs/encode.yaml.
# Cost: one pass of the model over the frames, minutes on a GPU.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY=python
# shellcheck source=../../../scripts/own_data.sh
source "$HERE/../../scripts/own_data.sh"
n=0
for cfg in configs/train_*.yaml; do
    name="$(basename "$cfg" .yaml)"; name="${name#train_}"
    own_selected "$name" || continue
    echo "== $name"
    own_encode "$name" "$cfg" configs/encode.yaml
    n=$((n + 1))
done
[ "$n" -gt 0 ] || { echo "02_encode: no train config selected (PHASES=${PHASES:-})" >&2; exit 1; }
