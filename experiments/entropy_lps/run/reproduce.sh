#!/usr/bin/env bash
# One entry for entropy_lps: runs this experiment's run/ steps in order, after a preflight.
#
#   bash experiments/entropy_lps/run/reproduce.sh --help | --check | --dry-run
#   bash experiments/entropy_lps/run/reproduce.sh
#
# Your own Li3PS4 run under $ENTROVAMP_DATA, with the names configs/train_alpha_Li_300K.yaml
# gives (the one config that ships), through the steps' own-data mode (OWN_DATA=1,
# scripts/own_data.sh): train, encode, S_config, the diagnosis, S_vib, every output in
# _reproduce/. The shared code is scripts/reproduce_lib.sh.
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

OWN_DATA_HOW="export ENTROVAMP_DATA=<the folder holding Data/LPS_ISOEXP/> with your chunk files under the names of configs/train_alpha_Li_300K.yaml (the MD: md/li3ps4/)"
GPU_HOW="a node with a CUDA GPU: each training is a GPU job (run/02_train.sh header)"

rp_head() {
    echo "entropy_lps: S_config of alpha, beta and gamma Li3PS4, 300-800 K (Li and S, 126 points),"
    echo "and S_vib of nine chains; Fig. 3 draws the committed arrays of figures/fig3_lps/figdata/."
}

rp_tail() {
    echo "variables: ENTROVAMP_DATA (own data); TRAIN_SET, ENCODE_SET, ENTROPY_SET, DIAGNOSE_SET,"
    echo "SVIB_SET (scripts/own_data.sh)"
}

own_cmd() { rp_cmd "$1"; rp_env OWN_DATA 1; }

rp_declare() {
    rp_step 02_train "train the shipped config's per-site model" "your run, GPU" "a GPU job"
    rp_step 02_encode "encode the model just trained; its frames' positions" "02_train" "minutes, GPU"
    rp_step 03_analyze "S_config" "an encoding" "minutes"
    rp_step 04_diagnose "are the states usable?" "an encoding" "minutes"
    rp_step 04_svib "S_vib" "the trajectories" "about 10 min, under 1 GB (streamed)"
    rp_route default "your own run (OWN_DATA=1): train -> encode -> S_config -> diagnosis -> S_vib"
    own_cmd 02_train
    own_cmd 02_encode
    own_cmd 03_analyze
    own_cmd 04_diagnose
    own_cmd 04_svib
    rp_note "every report is in $(rp_show "$OWN_OUT")/ (entropy_alpha_Li_300K.json, diagnose/, svib_alpha_Li_300K.json), the model in checkpoints/li3ps4/; nothing committed is overwritten"
}

train_configs() {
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
