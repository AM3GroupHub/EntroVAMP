#!/usr/bin/env bash
# Launch a single 400 K stage on one allocated GPU.
# An optional fifth argument supplies a newly selected starting state for NVT.
set -euo pipefail

if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 {alpha|cubic|hcp} {NPT|NVT} RUN_DIRECTORY MODEL.pt [SELECTED_NVT.data]" >&2
    exit 2
fi

phase=$1
stage=$2
run_dir=$3
model=$(realpath -- "$4")
case "$phase" in
    alpha|cubic|hcp) ;;
    *) echo "Unknown phase: $phase" >&2; exit 2 ;;
esac
case "$stage" in
    NPT|NVT) ;;
    *) echo "Unknown ensemble: $stage" >&2; exit 2 ;;
esac

code_dir=$(cd -- "$(dirname -- "$0")" && pwd)
inputs="$code_dir/$phase/$stage"
start_name=$(awk '$1 == "read_data" {print $2}' "$inputs/in.lammps")
start_file="$inputs/$start_name"
if [[ $# -eq 5 ]]; then
    if [[ "$stage" != NVT ]]; then
        echo "The optional selected state applies to the NVT stage." >&2
        exit 2
    fi
    start_file=$5
fi
for file in "$model" "$start_file"; do
    if [[ ! -f "$file" || ! -r "$file" ]]; then
        echo "Cannot read input file: $file" >&2
        exit 1
    fi
done

# Resolve the executable before switching directories so relative paths also work.
lmp=$(command -v -- "${LAMMPS_BIN:-lmp}") || {
    echo "Set LAMMPS_BIN to the LAMMPS executable with the MACE pair style." >&2
    exit 1
}
lmp=$(realpath -- "$lmp")
mkdir -p -- "$(dirname -- "$run_dir")"
mkdir -- "$run_dir"
cp -- "$inputs/in.lammps" "$run_dir/in.lammps"
cp -- "$start_file" "$run_dir/$start_name"
ln -s -- "$model" "$run_dir/potential.pt"
cd -- "$run_dir"
export OMP_NUM_THREADS=1
exec "$lmp" -k on g 1 -sf kk -pk kokkos newton on neigh half -in in.lammps
