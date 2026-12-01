#!/usr/bin/env bash
# Step 4: are the learned states usable? -> _work/run/diagnose/diagnosis.json, diagnosis.log
# and the figures _work/run/diagnose/<figure>_Ag.png; the printed diagnosis is in
# _work/logs/04_diagnose.out. On 182 frames expect "not usable": the check works, the
# quickstart did not fail.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
need 01_train 02_encode

RUN_DIR="$(cd "$WORK/run" && pwd -P)"
logged 04_diagnose "$PY" -m entrovamp.cli diagnose -c configs/diagnose.yaml \
    --set "run_dir=$RUN_DIR/encode_cache"
# the same verdict line `entrovamp diagnose` prints: the failed checks, and any that did not run
VERDICT="$("$PY" -c 'import json, sys; from entrovamp.diagnose import verdict_line; print(verdict_line(json.load(open(sys.argv[1]))))' "$WORK/run/diagnose/diagnosis.json")"
echo "04 diagnose: $VERDICT -> _work/run/diagnose/diagnosis.json"
