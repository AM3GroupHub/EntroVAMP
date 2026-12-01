#!/usr/bin/env bash
# Retrain the joint CV model (configs/joint_cv.yaml); only to rebuild the checkpoint: the
# paper's CVs and every number in expected/ come from the released
# agi_joint_kag14_mh1_380/best-epoch007-loss-6.8509.ckpt. A retraining permutes the states
# within a class block; what must survive is the basin separation (s_alpha ~0.15 in alpha,
# ~4 elsewhere), not the states, and it will not step-match the paper's run.
#
# Needs ENTROVAMP_DATA (the joint dataset, not released). Runs from the repository root: the
# run lands in <repository>/checkpoints/agi_es/<run>/. ENTROVAMP_SMOKE=1 runs the same config
# for 2 epochs of 10 batches into checkpoints/agi_es/_smoke/.
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"
# no data root: the released set in the clone, a data root that holds it only
export ENTROVAMP_DATA="${ENTROVAMP_DATA:-$REPO/data/released}"
PY="${ENTROVAMP_PY:-python}"
# the joint dataset the config names; a failed probe is told apart from an absent file
cfg=experiments/es_agi/configs/joint_cv.yaml
probe_err="$(mktemp)"
trap 'rm -f "$probe_err"' EXIT
probe=0
npz="$("$PY" -c 'import sys, yaml; from entrovamp.paths import resolve; print(resolve(yaml.safe_load(open(sys.argv[1]))["data"]["npz_path"]))' "$cfg" 2>"$probe_err")" || probe=$?
if [ "$probe" -ne 0 ] || [ -z "$npz" ]; then
    if [ "$probe" -ne 0 ]; then how="it exited with status $probe"; else how="it exited 0 but printed no path"; fi
    {
        echo "02_train: the interpreter $PY (\$ENTROVAMP_PY, default python) could not resolve data.npz_path of $cfg: $how. It must import entrovamp and yaml. Its stderr:"
        if [ -s "$probe_err" ]; then sed 's/^/    /' "$probe_err"; else echo "    (empty)"; fi
    } >&2
    exit 1
fi
if [ ! -f "$npz" ]; then
    echo "02_train: the joint dataset is not there: $npz. It is not released (data/README.md); with the released files only, build one from MD runs of your own (scripts/build_joint_dataset.py) and train on it (entrovamp train -c experiments/es_agi/configs/joint_cv.yaml --set data.npz_path=<it>)." >&2
    exit 1
fi
if [ "${ENTROVAMP_SMOKE:-0}" = "1" ]; then
    echo "== smoke: 2 epochs x 10 batches, into checkpoints/agi_es/_smoke/"
    "$PY" -m entrovamp.cli train -c experiments/es_agi/configs/joint_cv.yaml \
        --set training.num_epochs=2 --set training.limit_train_batches=10 \
        --set training.limit_val_batches=5 --set training.anneal_epochs=1 \
        --set training.lr_warmup_epochs=1 --set checkpoint_dir=checkpoints/agi_es/_smoke
else
    "$PY" -m entrovamp.cli train -c experiments/es_agi/configs/joint_cv.yaml
fi
