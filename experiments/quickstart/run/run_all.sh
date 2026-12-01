#!/usr/bin/env bash
# The whole workflow on the bundled 182-frame AgI slice, on CPU, no data root needed:
# train -> encode -> entropy -> diagnose -> S_vib -> check. One line per step; the
# commands' own output is in _work/logs/. Rerunning starts from a clean _work/.
set -euo pipefail
RUN="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# env.sh's refusals first, so a mistyped INPUT_DUMP leaves the previous _work/ in place
(source "$RUN/env.sh")
rm -rf "$RUN/../_work"
start=$SECONDS
for step in 01_train 02_encode 03_entropy 04_diagnose 05_svib 06_check; do
    bash "$RUN/$step.sh"
done
# the folder's own name: a copy for your trajectory reports its own _work/
echo "done in $((SECONDS - start)) s; outputs under experiments/$(basename "$(dirname "$RUN")")/_work/"
