#!/usr/bin/env bash
# Are these states usable? One report per phase, from the same configs as 03_analyze.sh:
# the K rule and spectral gap over a lag scan, per-state occupancy, the selected checkpoint,
# the sieve verdict with its margins, and the measured first-shell CN (a diagnostic, not
# the m of S_loc). For each model run/02_train.sh and run/02_encode.sh made from your own
# trajectories, into _reproduce/diagnose/entropy_<name>.json, .log and the figures
# (scripts/own_data.sh; PHASES, DIAGNOSE_SET as there).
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
