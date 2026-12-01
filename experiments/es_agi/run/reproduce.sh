#!/usr/bin/env bash
# One entry for es_agi: runs this experiment's run/ steps in order, after a preflight.
#
#   bash experiments/es_agi/run/reproduce.sh --help | --check | --dry-run
#   bash experiments/es_agi/run/reproduce.sh [--route default|latent|demo] [--arm A]
#
# The default route is the released models -> the decks -> one biased run -> its analysis
# page. A launch is yours to start on a GPU node: this script runs the engine in the
# foreground, as run/07_md.sh does, and never submits a job. --route demo runs the analysis
# alone on the bundled demo run (data/tiny/es_agi_demo_run/): no engine, no GPU.
# Variables: those of the steps (run/07_md.sh's header); RUNS_OUT defaults to _runs/ here.
# The shared code is scripts/reproduce_lib.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RP_PY="${ENTROVAMP_PY:-python}"
RP_PY_HOW="bash env/setup_env.sh, then conda activate ./.venv-entrovamp (README.md, Install); or ENTROVAMP_PY=<a Python with the package>"
# shellcheck source=../../../scripts/reproduce_lib.sh
source "$REPO/scripts/reproduce_lib.sh"

GPU_HOW="a node with a CUDA GPU; the launch is yours to start (this script never submits a job; the paper's batch launcher is md/es/agi/code/biased/es_agi_bundle.pbs)"
DEMO="$REPO/data/tiny/es_agi_demo_run/es380_agi_halpha_s2"     # its README gives the command
JOINT_CKPT="$RP_RELEASED/checkpoints/enhanced_sampling/training/agi_joint_kag14_mh1_380/best-epoch007-loss-6.8509.ckpt"
declare -A RUN_DIRS=() LAUNCH_DIRS=()   # per route: the folder step 10 reads, the launch's

rp_head() {
    echo "es_agi: AgI enhanced sampling at 380 K: Fig. 4, Extended Data Figs. 1 and 2, tab:es and tab:es_products."
    echo "A new run reproduces the paper's runs statistically, not exactly."
}

rp_options() {
    rp_option arm halpha_s1 "--arm A: the arm of the launch, <family>_s<N>, family halpha | path_hcp | path_cubic"
    rp_option run-dir "" "--run-dir D: the run folder step 10 analyses (default: the launch's, under RUNS_OUT)"
}

rp_tail() {
    echo "variables: ENTROVAMP_LMP, ENTROVAMP_POTENTIAL, ENV_SETUP (run/07_md.sh header); RUNS_OUT (default"
    echo "_runs/ here); outputs of step 10 in _reproduce/"
}

# the launch's output folder when the caller named none; the data root and the released CV
# files the launcher takes from the clone itself (scripts/es_launch.sh)
launch_env() { [ -n "${RUNS_OUT:-}" ] || rp_default RUNS_OUT "$HERE/_runs"; }

rp_declare() {
    local arm="${RP_OPT[arm]}" runs="${RUNS_OUT:-$HERE/_runs}" out="$HERE/_reproduce" dir
    case "$runs" in /*) ;; *) runs="$RP_CALLER/$runs" ;; esac
    rp_step 01_fetch "link the released models and the start configuration" "the clone" "19 s"
    rp_step 04_deck "write the three decks" "the clone" "34 s"
    rp_step 07_md "one biased run of the arm" "GPU, engine, potential" "8 min + 15 h, one A100"
    rp_step 08_mliap_latent "the latent in-model ML-IAP file and its decks" "engine Python, potential" "30 s"
    rp_step 09_md_latent "one biased run, the bias inside the pair style" "GPU, engine, potential" "8 min + 13 h, one A100"
    rp_step 10_analyze_run "first conversion, stacking, product, the diagnosis page" "CPU" "under 1 min"
    rp_skip 02_train "retrains the joint model; every number uses the released one (docs/experiments/es_agi.md, Retraining)"
    rp_skip 03_export "exports the CVs of a retrained joint model; the released CV files are used otherwise"

    rp_route default "released models -> deck -> one biased run -> its analysis page"
    rp_cmd 01_fetch
    rp_cmd 04_deck
    rp_cmd 07_md "$arm"
    launch_env
    LAUNCH_DIRS[default]="$runs/es380_agi_$arm"           # system.yaml es.arm_prefix
    dir="${RP_OPT[run-dir]:-${LAUNCH_DIRS[default]}}"
    analyze "$dir"
    rp_note "the record and the page of $(rp_show "$dir") are in $(rp_show "$out")/; a new run is one sample of the paper's 20 h_alpha runs (docs/experiments/es_agi.md, Analysing a run of your own)"

    rp_route latent "the latent model's in-model file and decks -> one biased run -> its page"
    rp_cmd 01_fetch
    rp_cmd 08_mliap_latent
    rp_cmd 09_md_latent "$arm"
    launch_env
    LAUNCH_DIRS[latent]="$runs/esml380mlp64_agi_$arm"      # configs/mliap_latent.yaml launch.run_prefix
    dir="${RP_OPT[run-dir]:-${LAUNCH_DIRS[latent]}}"
    analyze "$dir"
    rp_note "the record and the page of $(rp_show "$dir") are in $(rp_show "$out")/"

    rp_route demo "the analysis page of the bundled demo run: no engine, no GPU"
    # the demo README's command: the page at _reproduce/diagnosis_halpha_s2.png
    if [ -n "${RP_OPT[run-dir]}" ]; then
        # another folder: its page and its record named after it
        dir="${RP_OPT[run-dir]}"
        analyze "$dir" --page "$out/diagnosis_$(basename "$dir").png" --checkpoint "$JOINT_CKPT"
        rp_note "the page is $(rp_show "$out")/diagnosis_$(basename "$dir").png and the record $(rp_show "$out")/one_run_$(basename "$dir").json"
    else
        analyze "$DEMO" --page "$out/diagnosis_halpha_s2.png" --checkpoint "$JOINT_CKPT"
        rp_note "the page is $(rp_show "$out")/diagnosis_halpha_s2.png and the record $(rp_show "$out")/one_run_es380_agi_halpha_s2.json; the demo is a cut of one of the paper's runs, not a result (data/tiny/es_agi_demo_run/README.md)"
    fi
}

analyze() {      # <run folder> [--page FILE] [options]: step 10, its record and page in _reproduce/
    local dir="$1" out="$HERE/_reproduce" page
    shift
    page="$out/"
    if [ "${1:-}" = --page ]; then page="$2"; shift 2; fi
    case "$dir" in /*) ;; *) dir="$RP_CALLER/$dir" ;; esac
    RUN_DIRS[$RP_CUR_ROUTE]="$dir"
    rp_cmd 10_analyze_run "$dir" --plot "$page" --out "$out/one_run_$(basename "$dir").json" "$@"
    rp_mkdir "$out"
}

data_root_for_launch() {
    if [ -n "${ENTROVAMP_DATA:-}" ]; then
        rp_var ENTROVAMP_DATA "a data root" "an existing folder (run/07_md.sh header)" dir
    else
        rp_ok "ENTROVAMP_DATA: unset; the launch takes the released set in the clone as its data root"
    fi
}

engine_and_potential() {
    local ok=0
    rp_var ENTROVAMP_LMP "the MD engine (LAMMPS with KOKKOS, ML-IAP, PYTHON, PLUMED)" \
        "bash env/build_lammps.sh, then export ENTROVAMP_LMP=<its lmp> (docs/env_es.md, The MD engine)" exec || ok=1
    rp_var ENTROVAMP_POTENTIAL "the MACE-MH-1 matpes-r2scan ML-IAP export (not shipped)" \
        "MH1_FETCH=1 bash env/build_lammps.sh downloads and exports it; then export ENTROVAMP_POTENTIAL=<the .pt> (docs/env_es.md)" file || ok=1
    return "$ok"
}

rp_check_07_md() {
    local arm="${RP_OPT[arm]}" ok=0
    local -a pat=()
    rp_gpu "$GPU_HOW"
    engine_and_potential || ok=1
    rp_engine_python || ok=1
    data_root_for_launch || ok=1
    [ "$ok" = 0 ] || return 0
    if rp_selected 04_deck; then pat+=('^deck .* missing'); fi
    if rp_selected 01_fetch; then pat+=('^start configuration '); fi
    rp_launch_check 07_md "$arm" "${LAUNCH_DIRS[$RP_ROUTE]}" ${pat[@]+"${pat[@]}"}
}

rp_check_08_mliap_latent() {
    rp_var ENTROVAMP_POTENTIAL "the MACE-MH-1 matpes-r2scan ML-IAP export (not shipped)" \
        "MH1_FETCH=1 bash env/build_lammps.sh downloads and exports it; then export ENTROVAMP_POTENTIAL=<the .pt> (docs/env_es.md)" file || true
    rp_engine_python || true                    # the build also needs mace-torch there
}

rp_check_09_md_latent() {
    local arm="${RP_OPT[arm]}" ok=0
    local -a pat=()
    rp_gpu "$GPU_HOW"
    engine_and_potential || ok=1
    rp_engine_python || ok=1
    data_root_for_launch || ok=1
    [ "$ok" = 0 ] || return 0
    if rp_selected 08_mliap_latent; then pat+=('^the in-model file .* is missing' '^deck .* missing'); fi
    if rp_selected 01_fetch; then pat+=('^start configuration '); fi
    rp_launch_check 09_md_latent "$arm" "${LAUNCH_DIRS[$RP_ROUTE]}" ${pat[@]+"${pat[@]}"}
}

rp_check_10_analyze_run() {
    local dir="${RUN_DIRS[$RP_ROUTE]}"
    if [ -z "${RP_OPT[run-dir]}" ] && { rp_selected 07_md || rp_selected 09_md_latent; }; then
        return 0                             # the launch of this route writes it
    fi
    if [ -d "$dir" ]; then
        rp_ok "the run folder $(rp_show "$dir")"
    else
        rp_missing "the run folder $(rp_show "$dir")" "run the launch first (--from 7), or --run-dir <a run folder>"
    fi
    if [ "$RP_ROUTE" = demo ]; then
        if [ -f "$JOINT_CKPT" ]; then
            rp_ok "the released joint checkpoint, for the page's classifier panel"
        else
            rp_missing "the released joint checkpoint $(rp_show "$JOINT_CKPT")" "a clone that holds data/released/ (data/README.md)"
        fi
    fi
}

rp_main "$@"
