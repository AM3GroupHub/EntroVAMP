#!/usr/bin/env bash
# Sourced by every step: where things are.
# For your own trajectory, set INPUT_DUMP (docs/experiments/quickstart.md lists the other
# lines): a LAMMPS text dump with `id type xu yu zu vx vy vz` (or wrapped `x y z`;
# velocities only for step 5).
# A relative path is taken from the directory you run the steps from.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
BUNDLED_DUMP="$REPO/data/tiny/hcp-AgI-400K-slice.dump"
INPUT_DUMP="${INPUT_DUMP:-$BUNDLED_DUMP}"
case "$INPUT_DUMP" in /*) ;; *) INPUT_DUMP="$PWD/$INPUT_DUMP" ;; esac
if [ ! -f "$INPUT_DUMP" ]; then
    echo "INPUT_DUMP is not a file: $INPUT_DUMP (set it in run/env.sh, or export INPUT_DUMP=<your dump>)" >&2
    exit 1
fi

# Everything goes under _work/ (gitignored). The data root, which every path a config reads
# is relative to, is _work/data, where 01_train.sh links the input as traj.dump.
WORK="$HERE/_work"
export ENTROVAMP_DATA="$WORK/data"
# the package's interpreter: ENTROVAMP_PY, else PYTHON, else the first python on PATH
PY="${ENTROVAMP_PY:-${PYTHON:-python}}"
# torch's CPU threads: its default, every core, is slower for this tiny model
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
# a path as the caller types it: relative to the folder the step was run from, when inside it
CALLER="$PWD"
shown() { case "$1" in "$CALLER"/*) printf '%s' "${1#"$CALLER"/}" ;; *) printf '%s' "$1" ;; esac; }
cd "$HERE"
mkdir -p "$WORK/logs" "$ENTROVAMP_DATA"

# wrote <step>: has <step> written, under _work/, what the later steps read?
wrote() {
    case "$1" in
        01_train) [ -L "$WORK/run" ] && [ -f "$WORK/best_checkpoint.txt" ] ;;
        02_encode) compgen -G "$WORK/run/encode_cache/encode_*.npz" > /dev/null ;;
        03_entropy) compgen -G "$WORK/run/entropy/entropy_*.json" > /dev/null ;;
        04_diagnose) [ -f "$WORK/run/diagnose/diagnosis.json" ] ;;
        05_svib) [ -f "$WORK/svib_hcp.json" ] ;;
    esac
}
# need <step>...: refuse, in one line, a step run before an earlier one it reads from
need() {
    local step what w
    w="$(shown "$WORK")"
    for step in "$@"; do
        wrote "$step" && continue
        case "$step" in
            01_train) what="no trained model yet ($w/best_checkpoint.txt, $w/run/" ;;
            02_encode) what="no encoding yet ($w/run/encode_cache/" ;;
            03_entropy) what="no entropy report yet ($w/run/entropy/" ;;
            04_diagnose) what="no diagnosis yet ($w/run/diagnose/" ;;
            05_svib) what="no S_vib report yet ($w/svib_hcp.json" ;;
        esac
        echo "$(basename "$0" .sh): $what; step $step writes it): run bash $(shown "$HERE/run/$step.sh") first (bash $(shown "$HERE/run/run_all.sh") runs every step in order)" >&2
        exit 1
    done
}

# logged <name> <command...>: output to _work/logs/<name>.out / .err; on failure, the end of the error log
logged() {
    local name="$1"; shift
    if ! "$@" >"$WORK/logs/$name.out" 2>"$WORK/logs/$name.err"; then
        echo "FAILED: $*" >&2
        tail -n 25 "$WORK/logs/$name.err" >&2
        exit 1
    fi
}
