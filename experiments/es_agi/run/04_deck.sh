#!/usr/bin/env bash
# Write the three production bias decks (h_alpha, path_hcp, path_cubic) from
# configs/deck_*.yaml into _deck/, from the recorded basin anchors.
# Cost: about 30 s.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${ENTROVAMP_PY:-python}"
for flavour in halpha path_hcp path_cubic; do
    "$PY" -m entrovamp.cli deck -c "configs/deck_$flavour.yaml" > /dev/null
done
echo "04_deck: the three decks are in _deck/ (from the recorded anchors), not compared with the paper's, whose runs are not released"
