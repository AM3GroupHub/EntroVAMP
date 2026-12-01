#!/usr/bin/env bash
# Step 6: check what steps 1-5 wrote against expected/quickstart.json: files, keys, finite
# values, orderings; no number is pinned. That file describes the bundled slice, so on
# another trajectory this step skips and passes.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

if [ "$(basename "$INPUT_DUMP")" != "$(basename "$BUNDLED_DUMP")" ]; then
    echo "06 check:    skipped: expected/quickstart.json describes the bundled slice, not $(basename "$INPUT_DUMP"); the verdict on your states is in _work/logs/04_diagnose.out"
    exit 0
fi
need 01_train 02_encode 03_entropy 04_diagnose 05_svib
if "$PY" run/check_expected.py "$HERE"; then
    echo "06 check:    every file, key and ordering in expected/quickstart.json is there"
else
    echo "06 check:    FAILED against expected/quickstart.json (problems above)" >&2
    exit 1
fi
