#!/usr/bin/env bash
# Step 3: the configurational entropy from the run folder's encode cache
# -> _work/run/entropy/entropy_<element>.json (the element of configs/entropy.yaml).
# Before step 4, which reuses this report.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
need 01_train 02_encode

RUN_DIR="$(cd "$WORK/run" && pwd -P)"
logged 03_entropy "$PY" -m entrovamp.cli entropy -c configs/entropy.yaml \
    --set "run_dir=$RUN_DIR/encode_cache"
# the report's path is in the JSON the command printed, so no element is written here
REPORT="$("$PY" -c 'import json, sys; print(json.load(open(sys.argv[1]))["written_to"])' "$WORK/logs/03_entropy.out")"
LINE="$("$PY" -c 'import json, sys; d = json.load(open(sys.argv[1])); print("S_config = {:.3f} J/(K mol {}) ({}, m = {})".format(d["S_config"], d["element"], d["estimator"], d["m"]))' "$REPORT")"
echo "03 entropy:  $LINE -> _work/run/entropy/$(basename "$REPORT")"
