#!/usr/bin/env bash
# The census's first conversion, stacking and product of ONE run folder: analysis/one_run.py DIR.
#   bash run/10_analyze_run.sh DIR [-c configs/census.yaml] [--out JSON] [--dump F] [--colvar F]
#                              [--plot [OUT]] [--checkpoint CKPT]
# DIR, --out, --plot, --checkpoint, --dump and --colvar are relative to the caller, -c to the
# experiment folder. Writes only --out and the --plot page. No md/ link, GPU or export.
# Cost on one CPU node, measured: the record alone 20 s (an archived 1 ns run) and 9 s (a 270 ps
# run); with --plot 39 s and 20 s.
set -euo pipefail
if [[ $# -lt 1 || "$1" == -* ]]; then
    echo "usage: bash run/10_analyze_run.sh DIR [-c CONFIG] [--out JSON] [--dump F] [--colvar F]" >&2
    echo "         [--plot [OUT]] [--checkpoint CKPT]" >&2
    exit 2
fi
if [[ ! -d "$1" ]]; then
    echo "10_analyze_run: $1 is not a folder (give the run folder of run/07_md.sh)" >&2
    exit 2
fi
DIR="$(cd "$1" && pwd)"
shift
args=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out|--dump|--colvar|--checkpoint)
            [[ $# -ge 2 ]] || { echo "10_analyze_run: $1 needs a value" >&2; exit 2; }
            v="$2"; [[ "$v" == /* ]] || v="$PWD/$v"; args+=("$1" "$v"); shift 2 ;;
        --plot)                           # bare: diagnosis_<run>.png in the caller's folder
            if [[ $# -ge 2 && "$2" != -* ]]; then
                v="$2"; [[ "$v" == /* ]] || v="$PWD/$v"; args+=(--plot "$v"); shift 2
            else
                args+=(--plot "$PWD/"); shift
            fi ;;
        *) args+=("$1"); shift ;;
    esac
done
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$HERE"
PY="${ENTROVAMP_PY:-python}"
"$PY" analysis/one_run.py "$DIR" ${args[@]+"${args[@]}"}
