#!/usr/bin/env bash
# One entry for quickstart, the same as every experiment's: --help, --check, --dry-run and a
# range of steps. The whole route is run/run_all.sh, which stays the entry the README names
# (it starts from a clean _work/); --from/--to run single steps. INPUT_DUMP is read as
# run/env.sh reads it. The shared code is scripts/reproduce_lib.sh.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
RP_PY="${ENTROVAMP_PY:-${PYTHON:-python}}"     # as run/env.sh
RP_PY_HOW="bash env/setup_env.sh, then conda activate ./.venv-entrovamp (README.md, Install); or ENTROVAMP_PY=<a Python with the package>"
# shellcheck source=../../../scripts/reproduce_lib.sh
source "$REPO/scripts/reproduce_lib.sh"

rp_head() {
    echo "$(basename "$HERE"): the whole workflow on one trajectory, on CPU: train, encode, S_config, the"
    echo "diagnosis, S_vib. On the bundled 182-frame slice it is a demo, not a result of the paper."
}

rp_tail() { echo "variables: INPUT_DUMP (default: the bundled slice; run/env.sh), ENTROVAMP_PY"; }

rp_declare() {
    rp_step 01_train "link the trajectory, train a tiny model" "CPU" "most of the 65 s"
    rp_step 02_encode "per-atom state probabilities" "CPU" "seconds"
    rp_step 03_entropy "S_config from the encoding" "CPU" "seconds"
    rp_step 04_diagnose "are the states usable? figures" "CPU" "seconds"
    rp_step 05_svib "S_vib from the velocities" "vx vy vz in the dump" "seconds"
    rp_step 06_check "the files against expected/quickstart.json" "the bundled slice" "seconds"
    rp_step run_all "the six steps above, from a clean _work/" "CPU" "about a minute (the quickstart page, docs/experiments/, Timing)"
    rp_route default "train -> encode -> S_config -> diagnosis -> S_vib -> check"
    local s
    for s in 01_train 02_encode 03_entropy 04_diagnose 05_svib 06_check; do rp_cmd "$s"; done
    rp_whole run_all
    local docs="$REPO/docs/experiments"    # the quickstart's page, also for a copy of this folder
    rp_note "every output is under $(rp_show "$HERE/_work")/; the lines one changes for a trajectory of one's own are in $(rp_show "$docs/quickstart.md"), \"Your own trajectory\""
}

input_dump() {
    local f="${INPUT_DUMP:-$REPO/data/tiny/hcp-AgI-400K-slice.dump}"
    case "$f" in /*) ;; *) f="$RP_CALLER/$f" ;; esac
    printf '%s' "$f"
}

rp_check_01_train() {
    local f; f="$(input_dump)"
    if [ -f "$f" ]; then
        rp_ok "the trajectory $(rp_show "$f") (INPUT_DUMP; unset: the bundled slice)"
    else
        rp_missing "the trajectory $(rp_show "$f") (INPUT_DUMP)" "export INPUT_DUMP=<a LAMMPS text dump> (run/env.sh)"
    fi
}

# earlier <step>...: from --from past a step, the output it writes and the later steps read
# (as run/env.sh's `wrote`), there or missing
wrote() {
    local work="$HERE/_work"
    case "$1" in
        01_train) [ -L "$work/run" ] && [ -f "$work/best_checkpoint.txt" ] ;;
        02_encode) compgen -G "$work/run/encode_cache/encode_*.npz" > /dev/null ;;
        03_entropy) compgen -G "$work/run/entropy/entropy_*.json" > /dev/null ;;
        04_diagnose) [ -f "$work/run/diagnose/diagnosis.json" ] ;;
        05_svib) [ -f "$work/svib_hcp.json" ] ;;
    esac
}
earlier() {
    local step work; work="$(rp_show "$HERE/_work")"
    local -A what=([01_train]="the trained model, $work/best_checkpoint.txt and run/"
                   [02_encode]="the encoding in $work/run/encode_cache/"
                   [03_entropy]="the entropy report in $work/run/entropy/"
                   [04_diagnose]="the diagnosis $work/run/diagnose/diagnosis.json"
                   [05_svib]="$work/svib_hcp.json")
    for step in "$@"; do
        if rp_selected "$step"; then continue; fi
        if wrote "$step"; then
            rp_ok "${what[$step]} (step $step)"
        else
            rp_missing "${what[$step]} (step $step)" "run --from $step, or bash $(rp_show "$HERE/run/$step.sh")"
        fi
    done
}

rp_check_02_encode() { earlier 01_train; }
rp_check_03_entropy() { earlier 01_train 02_encode; }
rp_check_04_diagnose() { earlier 01_train 02_encode; }
rp_check_06_check() { earlier 01_train 02_encode 03_entropy 04_diagnose 05_svib; }

rp_check_05_svib() {
    local f header; f="$(input_dump)"
    [ -f "$f" ] || return 0
    header="$(grep -m 1 '^ITEM: ATOMS' "$f" || true)"
    local -a cols
    read -r -a cols <<< "$header"
    if [[ " ${cols[*]} " == *" vx "* && " ${cols[*]} " == *" vy "* && " ${cols[*]} " == *" vz "* ]]; then
        rp_ok "velocities in the trajectory (vx vy vz), for step 05"
    else
        rp_missing "velocities in the trajectory (vx vy vz), for step 05" "a dump with vx vy vz columns, or --to 4"
    fi
}

rp_main "$@"
