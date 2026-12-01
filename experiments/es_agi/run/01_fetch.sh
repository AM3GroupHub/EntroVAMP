#!/usr/bin/env bash
# The released inputs of es_agi, as symlinks, never copies. Rerunning is a no-op.
#
# What each variable makes it write:
#   always               the released set in the clone (data/released/) is checked against
#                        data/released/manifest.json (size and sha256), and
#                        <repository>/checkpoints/agi_es/ gets two run folders of links
#                        (scripts/link_run.py): agi_joint_kag14_mh1_380 (the joint model)
#                        and kag14_380_mlp64_s42 (the latent head)
#   ENTROVAMP_DATA       unset: the launch's start configuration is linked into
#                        md/es/agi/results/ too (unless md/ has it, ENTROVAMP_MD is set or
#                        md/results_map.yaml exists). Set: a data root of yours, read only;
#                        the step checks that it holds the joint dataset 02_train.sh and
#                        03_export.sh read, and links nothing into md/
#   ENTROVAMP_PY         the interpreter (default: python)
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$HERE"
PY="${ENTROVAMP_PY:-python}"

R="$REPO/data/released/checkpoints/enhanced_sampling"
"$PY" "$REPO/scripts/fetch_data.py" es_agi --quiet > /dev/null
"$PY" "$REPO/scripts/link_run.py" "$R/training/agi_joint_kag14_mh1_380" \
    --root "$REPO/checkpoints/agi_es" > /dev/null
"$PY" "$REPO/scripts/link_run.py" "$R/heads/kag14_380_mlp64_s42" \
    --root "$REPO/checkpoints/agi_es" --model-glob head.pt > /dev/null
said="the 7 released files in data/released/ match data/released/manifest.json (sha256) and checkpoints/agi_es/ links agi_joint_kag14_mh1_380 and kag14_380_mlp64_s42 (the latent head) to them"

if [ -n "${ENTROVAMP_DATA:-}" ]; then
    npz="$ENTROVAMP_DATA/enhanced_sampling/AgI_380K/datasets/agi_joint_mh1_380.npz"
    if [ ! -e "$npz" ]; then
        echo "01_fetch: $said; ENTROVAMP_DATA=$ENTROVAMP_DATA lacks the joint dataset ($npz), which is not released: build it from your MD with scripts/build_joint_dataset.py (docs/joint_model.md), or unset ENTROVAMP_DATA to use the released set alone (docs/experiments/es_agi.md, 'From a clone')"
        exit 1
    fi
    echo "01_fetch: $said; the joint dataset is under the data root"
    exit 0
fi

# the launch's start configuration (system.yaml es.md.start), an md/ companion: linked to
# the released file unless md/ already has it or a map of yours makes md/ links
start="$("$PY" - "$REPO" <<'PY'
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

repo = Path(sys.argv[1])
start = yaml.safe_load(open("system.yaml"))["es"]["md"]["start"]
system, name = start["md_run"].rsplit("/", 1)
results = repo / "md" / system / "results"
run = next(r for r in yaml.safe_load((results / "manifest.yaml").read_text())["runs"]
           if r["name"] == name)
rel = run["companions"][start["companion"]]
link = results / rel
what = f"the start configuration ({start['md_run']}, {start['companion']})"
entry = next(f for exp in json.loads((repo / "data/released/manifest.json").read_text())
             ["experiments"].values() for f in exp["files"] if f.get("md") == f"{system}/{rel}")
src = repo / "data" / "released" / entry["path"]
said = f"md/{system}/results/{rel} links {what} to the released one"
if os.path.lexists(link):
    print(said if link.resolve() == src.resolve() else f"{what} is already in md/ ({rel})")
elif os.environ.get("ENTROVAMP_MD") or (repo / "md" / "results_map.yaml").is_file():
    print(f"{what} is left to your md/ map (python md/link_results.py {system})")
else:
    if hashlib.sha256(src.read_bytes()).hexdigest() != entry["sha256"]:
        sys.exit(f"01_fetch: {src.relative_to(repo)} is not the released bytes")
    link.parent.mkdir(parents=True, exist_ok=True)
    os.symlink(os.path.relpath(src, link.parent), link)
    print(said)
PY
)"
echo "01_fetch: no data root: $said; $start; the MD runs and the joint dataset are not released (docs/experiments/es_agi.md, 'From a clone')"
