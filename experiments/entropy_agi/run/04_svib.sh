#!/usr/bin/env bash
# S_vib of your own trajectories (the train configs' frames), into _reproduce/svib_<phase>.json,
# the difference from the paper's value (expected/agi_entropy.json, SI tab:agi_entropy)
# printed, not checked (scripts/own_data.sh; PHASES, SVIB_SET as there). The recipe is in
# configs/svib_<phase>.yaml; the values are per mole of atoms.
# Cost: a few minutes for all three, about 8-9 GB peak memory.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY=python
# shellcheck source=../../../scripts/own_data.sh
source "$HERE/../../scripts/own_data.sh"
for ph in alpha hcp cubic; do
    own_selected "$ph" || continue
    echo "== $ph (S_vib, own data)"
    own_svib_sets "configs/train_${ph}.yaml" "$ph"
    python -m entrovamp.cli svib -c "configs/svib_${ph}.yaml" "${OWN_SETS[@]}" \
        --set "out=$OWN_OUT/svib_${ph}.json"
    own_compare "$OWN_OUT/svib_${ph}.json" expected/agi_entropy.json "phases.$ph.S_vib" "$ph"
done
