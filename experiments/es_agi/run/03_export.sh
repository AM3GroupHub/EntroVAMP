#!/usr/bin/env bash
# Export the three floored-KL class CVs (s_alpha, s_cubic, s_hcp) from the joint checkpoint
# as TorchScript, and measure q_ref on each phase's held-out tail and the 3 x 3 basin-anchor
# table the decks read. The files carry the campaign's recorded q_ref (configs/export.yaml);
# _export/export_manifest.json records the measured one beside it.
#
# Needs ENTROVAMP_DATA (the joint dataset, not released) and the run folder run/01_fetch.sh
# links (configs/export.yaml: run, checkpoint; $ENTROVAMP_RUNS moves the root).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
cd "$HERE"
# no data root: the released set in the clone, a data root that holds it only
export ENTROVAMP_DATA="${ENTROVAMP_DATA:-$REPO/data/released}"
PY="${ENTROVAMP_PY:-python}"
# the joint dataset q_ref and the anchors are measured on; a failed probe is told apart from an absent file
cfg=configs/export.yaml
probe_err="$(mktemp)"
trap 'rm -f "$probe_err"' EXIT
probe=0
npz="$("$PY" -c 'import sys, yaml; from entrovamp.paths import resolve; print(resolve(yaml.safe_load(open(sys.argv[1]))["npz_path"]))' "$cfg" 2>"$probe_err")" || probe=$?
if [ "$probe" -ne 0 ] || [ -z "$npz" ]; then
    if [ "$probe" -ne 0 ]; then how="it exited with status $probe"; else how="it exited 0 but printed no path"; fi
    {
        echo "03_export: the interpreter $PY (\$ENTROVAMP_PY, default python) could not resolve npz_path of experiments/es_agi/$cfg: $how. It must import entrovamp and yaml. Its stderr:"
        if [ -s "$probe_err" ]; then sed 's/^/    /' "$probe_err"; else echo "    (empty)"; fi
    } >&2
    exit 1
fi
if [ ! -f "$npz" ]; then
    echo "03_export: the joint dataset is not there: $npz. The export measures q_ref and the basin anchors on it, and it is not released (data/README.md): with the released files only this step cannot run; the CV files the runs load are released, exported by this repository from the released checkpoint (data/released/checkpoints/enhanced_sampling/cv/agi380/ in the repository; run/07_md.sh takes them from there when no data root is set)." >&2
    exit 1
fi
"$PY" -m entrovamp.cli export-cv -c configs/export.yaml
"$PY" - <<'PY'
import json
m = json.load(open("_export/export_manifest.json"))
for ph, q in m["q_ref"].items():
    print(f"  q_ref {ph}: {q['route']}, {q['n_frames']} frames of tail {q['test_slice']}, "
          f"max rel deviation from the recorded vector {q.get('q_ref_max_rel_dev')}")
for ph, row in m["anchors"].items():
    print(f"  anchors {ph} ({row['n_frames']} frames): " + "  ".join(
        f"{k} {v['mean']:.6f} +- {v['sd']:.6f}" for k, v in row.items()
        if k.startswith("s_")))
PY
