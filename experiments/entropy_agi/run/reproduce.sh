#!/usr/bin/env bash
# One entry for entropy_agi: runs this experiment's run/ steps in order, after a preflight.
#
#   bash experiments/entropy_agi/run/reproduce.sh --help | --check | --dry-run
#   bash experiments/entropy_agi/run/reproduce.sh
#
# Your own three 400 K runs under $ENTROVAMP_DATA/Data/AgI/, with the names the train configs
# give, through the steps' own-data mode (OWN_DATA=1, scripts/own_data.sh): train, encode,
# S_config, the diagnosis, S_vib, every output in _reproduce/. PHASES limits the phases
# (e.g. PHASES=hcp). The shared code is scripts/reproduce_lib.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RP_PY=python                       # the steps call `python`
RP_PY_HOW="bash env/setup_env.sh, then conda activate ./.venv-entrovamp (README.md, Install): the steps run the python on PATH"
# shellcheck source=../../../scripts/reproduce_lib.sh
source "$REPO/scripts/reproduce_lib.sh"
PY="$RP_PY"
# shellcheck source=../../../scripts/own_data.sh
source "$REPO/scripts/own_data.sh"

OWN_DATA_HOW="export ENTROVAMP_DATA=<the folder holding Data/AgI/> with your dumps under the names of configs/train_<phase>.yaml (what is recorded of the MD: md/agi/README.md)"
GPU_HOW="a node with a CUDA GPU: training is about 1.5 to 1.8 h per phase on one A100"
rp_head() {
    echo "entropy_agi: S_config and S_vib of alpha, beta (hcp) and gamma (cubic) AgI at 400 K:"
    echo "the AgI entropy table (tab:agi_entropy), the AgI values of Fig. 2."
}

rp_tail() {
    echo "variables: ENTROVAMP_DATA (the data root the configs read under); PHASES, and TRAIN_SET,"
    echo "ENCODE_SET, ENTROPY_SET, DIAGNOSE_SET, SVIB_SET (--set overrides; scripts/own_data.sh)"
}

own_cmd() { rp_cmd "$1"; rp_env OWN_DATA 1; }

rp_declare() {
    rp_step 02_train "train one per-site model per phase" "your dumps, GPU" "about 1.5 to 1.8 h per phase, one A100"
    rp_step 02_encode "encode the models just trained; their frames' positions" "02_train" "minutes, GPU"
    rp_step 03_analyze "S_config per phase" "an encoding" "minutes per phase"
    rp_step 04_diagnose "are the states usable? one report per phase" "an encoding" "minutes per phase"
    rp_step 04_svib "S_vib per phase" "the dumps" "a few minutes, 8-9 GB"
    rp_route default "your own runs (OWN_DATA=1): train -> encode -> S_config -> diagnosis -> S_vib"
    own_cmd 02_train
    own_cmd 02_encode
    own_cmd 03_analyze
    own_cmd 04_diagnose
    own_cmd 04_svib
    rp_note "every report is in $(rp_show "$OWN_OUT")/ (entropy_<phase>.json, diagnose/, svib_<phase>.json), the models in checkpoints/agi/; nothing committed is overwritten"
}

train_configs() {    # the train configs of the selected phases
    local cfg name
    for cfg in "$HERE"/configs/train_*.yaml; do
        name="$(basename "$cfg" .yaml)"
        if own_selected "${name#train_}"; then printf '%s\n' "$cfg"; fi
    done
}

own_inputs() {
    local -a cfgs
    mapfile -t cfgs < <(train_configs)
    rp_var ENTROVAMP_DATA "the data root holding your own trajectories" "$OWN_DATA_HOW" dir || return 0
    rp_probe inputs --data-how "$OWN_DATA_HOW" ${cfgs[@]+"${cfgs[@]}"}
}

# what an earlier own-data step writes, when that step is not in the selected range
own_needs() {        # <step that writes it> <what> <file pattern, %s the name>
    local step="$1" what="$2" pat="$3" cfg name f
    rp_selected "$step" && return 0
    while IFS= read -r cfg; do
        name="$(basename "$cfg" .yaml)"; name="${name#train_}"
        # shellcheck disable=SC2059
        f="$(printf "$pat" "$name")"
        if [ -f "$f" ]; then rp_ok "$what of $name: $(rp_show "$f")"
        else rp_missing "$what of $name: $(rp_show "$f")" "run/$step.sh with OWN_DATA=1 (--from $step)"; fi
    done < <(train_configs)
}

rp_check_02_train() { own_inputs; rp_gpu "$GPU_HOW"; }
rp_check_02_encode() { own_inputs; own_needs 02_train "the recorded model" "$OWN_OUT/runs/%s.ckpt"; }
rp_check_03_analyze() { own_needs 02_encode "the positions" "$OWN_OUT/traj/%s.npz"; }
rp_check_04_diagnose() { rp_check_03_analyze; }
rp_check_04_svib() { own_inputs; }

rp_main "$@"
