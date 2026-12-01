#!/usr/bin/env bash
# Are these states usable? `entrovamp diagnose` on each model run/02_train.sh and
# run/02_encode.sh made from your own trajectories, into _reproduce/diagnose/entropy_<name>.json
# (scripts/own_data.sh; PHASES, DIAGNOSE_SET as there). The deciding checks: the lag scan
# (over-split when lambda_K < -0.02 at any lag up to 10 ps), the spectral gap (gap_max 200)
# and the softmax confidence; for S also the own-motion check. Occupancy, the sieve margins,
# the measured CN and the entropy are information. Cost: a few minutes and 10-30 GB.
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
    own_diagnose "$name" "configs/entropy_$name.yaml"
done
