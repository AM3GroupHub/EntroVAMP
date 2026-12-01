#!/usr/bin/env bash
# S_vib of your own run (the frames of configs/train_*.yaml, under ENTROVAMP_DATA), by the
# recipe of the chain's configs/svib_<phase>_<T>K.yaml, into _reproduce/svib_<name>.json; the
# difference from the chain's pinned value (expected/lps_svib.json) is printed, not checked
# (scripts/own_data.sh). Cost: about 10 min, under 1 GB (streamed;
# docs/experiments/entropy_lps.md, "S_vib of the iso exp-cell chains").
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY=python
# shellcheck source=../../../scripts/own_data.sh
source "$HERE/../../scripts/own_data.sh"
for cfg in configs/train_*.yaml; do
    name="$(basename "$cfg" .yaml)"; name="${name#train_}"
    own_selected "$name" || continue
    ph="${name%%_*}_${name##*_}"     # the chain: alpha_Li_300K -> alpha_300K
    echo "== $ph (S_vib, own data)"
    own_svib_sets "$cfg" "${ph%%_*}"
    python -m entrovamp.cli svib -c "configs/svib_${ph}.yaml" "${OWN_SETS[@]}" \
        --set "out=$OWN_OUT/svib_${name}.json"
    own_compare "$OWN_OUT/svib_${name}.json" expected/lps_svib.json \
        "runs.$ph.S_vib_classical_ours" "$ph"
done
