#!/usr/bin/env bash
# The MD engine of the enhanced sampling: LAMMPS (Kokkos CUDA, ML-IAP + PYTHON, PLUMED at
# runtime) built into LAMMPS_BUILD_DIR as lmp and env_lmp.sh, then optionally the MACE-MH-1
# potential export mace-mh-1_<MH1_HEAD>-mliap_cueq_fp32.pt there (docs/env_es.md).
# Variables: LAMMPS_SRC, LAMMPS 10 Dec 2025: git clone https://github.com/lammps/lammps.git
#   git -C lammps checkout a51f9ba0e719be544293987bb3cbd9939f1b01ee; LAMMPS_BUILD_DIR, empty and
#   outside the repository; MLIAP_PY (env/setup_mliap_env.sh); PLUMED_PREFIX (env/build_plumed.sh,
#   default $ENTROVAMP_ENV); KOKKOS_ARCH (AMPERE80); JOBS (16); MH1_MODEL, or
#   MH1_FETCH (1: download it, accepting its ASL licence); MH1_HEAD (matpes_r2scan, the only
#   value); MH1_EXPORT_ONLY (1: export only). Needs nvcc >= 12.2, g++ >= 10.4 (not 11.0.x),
#   cmake >= 3.22.
# Usage: LAMMPS_SRC=... LAMMPS_BUILD_DIR=... MLIAP_PY=... [MH1_FETCH=1] bash env/build_lammps.sh
set -euo pipefail
echo "env/build_lammps.sh: TRANSCRIBED from the campaign's recipe (see its header and docs/env_es.md)"

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# The foundation model, as its authors publish it: the release asset and its sha256 (the
# value GitHub lists for the asset, 59208139 bytes; docs/env_es.md).
MH1_URL="https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model"
MH1_SHA256="a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47"
: "${LAMMPS_SRC:?a LAMMPS source checkout, version 10 Dec 2025 (see the header)}"
: "${LAMMPS_BUILD_DIR:?an empty folder for the build}"
: "${MLIAP_PY:?the Python LAMMPS embeds for mliap unified (see the header)}"
PLUMED_PREFIX="${PLUMED_PREFIX:-${ENTROVAMP_ENV:-}}"
: "${PLUMED_PREFIX:?a PLUMED 2.10.0 prefix with metatomic (env/build_plumed.sh)}"
KOKKOS_ARCH="${KOKKOS_ARCH:-AMPERE80}"
JOBS="${JOBS:-16}"
# Paths made absolute first: the build cd's into LAMMPS_BUILD_DIR. A bare MLIAP_PY is looked up on PATH.
abs() { case "$1" in /*) printf '%s' "$1" ;; *) printf '%s' "$PWD/$1" ;; esac; }
LAMMPS_SRC="$(abs "$LAMMPS_SRC")"
LAMMPS_BUILD_DIR="$(abs "$LAMMPS_BUILD_DIR")"
PLUMED_PREFIX="$(abs "$PLUMED_PREFIX")"
[ -z "${MH1_MODEL:-}" ] || MH1_MODEL="$(abs "$MH1_MODEL")"
FETCH=0
[ -n "${MH1_MODEL:-}" ] || [ "${MH1_FETCH:-0}" != 1 ] || FETCH=1
# no file of the foundation model in the repository's tree (.github/CONTRIBUTING.md)
if [ -n "${MH1_MODEL:-}" ] || [ "$FETCH" = 1 ]; then
    case "$LAMMPS_BUILD_DIR/" in "$(cd "$HERE/.." && pwd)/"*)
        echo "LAMMPS_BUILD_DIR=$LAMMPS_BUILD_DIR is inside the repository: the export (and MH1_FETCH's download) would write MACE-MH-1's weights there; give a folder outside it"; exit 1 ;;
    esac
fi
case "$MLIAP_PY" in
    */*) MLIAP_PY="$(abs "$MLIAP_PY")" ;;
    *) MLIAP_PY="$(command -v "$MLIAP_PY")" || { echo "MLIAP_PY: no $MLIAP_PY on PATH"; exit 1; } ;;
esac
# MH1_EXPORT_ONLY=1: the export alone, into an existing build (the build needs no GPU, the export should have one).
EXPORT_ONLY="${MH1_EXPORT_ONLY:-0}"
if [ "$EXPORT_ONLY" = 1 ]; then
    [ -n "${MH1_MODEL:-}" ] || [ "$FETCH" = 1 ] || {
        echo "MH1_EXPORT_ONLY=1 needs MH1_MODEL or MH1_FETCH=1"; exit 1; }
    [ -x "$LAMMPS_BUILD_DIR/lmp" ] && [ -f "$LAMMPS_BUILD_DIR/env_lmp.sh" ] || {
        echo "MH1_EXPORT_ONLY=1: no lmp and env_lmp.sh in $LAMMPS_BUILD_DIR (build first)"; exit 1; }
elif [ -e "$LAMMPS_BUILD_DIR" ] && [ -n "$(ls -A "$LAMMPS_BUILD_DIR")" ]; then
    echo "LAMMPS_BUILD_DIR=$LAMMPS_BUILD_DIR is not empty: give an empty or new folder"; exit 1
fi
[ -z "${MH1_MODEL:-}" ] || [ -f "$MH1_MODEL" ] || { echo "MH1_MODEL=$MH1_MODEL is not a file"; exit 1; }
MH1_HEAD="${MH1_HEAD:-matpes_r2scan}"
case "$MH1_HEAD" in
    matpes_r2scan) MH1_SYSTEM=es_agi ;;
    *) echo "MH1_HEAD=$MH1_HEAD: matpes_r2scan (AgI)"; exit 1 ;;
esac
# The tools (versions: the header), before the slow import of MLIAP_PY; not needed to export only.
if [ "$EXPORT_ONLY" != 1 ]; then
# at_least <have> <need>: true when version <have> >= <need>.
at_least() { [ "$(printf '%s\n%s\n' "$2" "$1" | sort -V | head -1)" = "$2" ]; }
for t in nvcc g++ cmake; do
    command -v "$t" >/dev/null || {
        echo "no $t on PATH: nvcc >= 12.2, g++ >= 10.4 and cmake >= 3.22 are needed"; exit 1; }
done
NVCC_V="$(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"
at_least "$NVCC_V" 12.2 || { echo "nvcc $NVCC_V on PATH: >= 12.2 is needed (header)"; exit 1; }
GXX_V="$(g++ -dumpfullversion 2>/dev/null || g++ -dumpversion)"
{ at_least "$GXX_V" 10.4 && ! at_least "$GXX_V" 11.0 || at_least "$GXX_V" 11.1; } || {
    echo "g++ $GXX_V ($(command -v g++)) on PATH: >= 10.4 and not 11.0.x is needed (header)"; exit 1; }
CMAKE_V="$(cmake --version | sed -n '1s/.* \([0-9][0-9.]*\).*/\1/p')"
at_least "$CMAKE_V" 3.22 || { echo "cmake $CMAKE_V on PATH: >= 3.22 is needed (header)"; exit 1; }
echo "tools: nvcc $NVCC_V, g++ $GXX_V ($(command -v g++)), cmake $CMAKE_V"
fi
grep -q '"10 Dec 2025"' "$LAMMPS_SRC/src/version.h" || {
    echo "$LAMMPS_SRC is not LAMMPS 10 Dec 2025 (src/version.h); the campaign built that"; exit 1; }
test -f "$PLUMED_PREFIX/lib/libplumedKernel.so" || {
    echo "no $PLUMED_PREFIX/lib/libplumedKernel.so: build PLUMED first (env/build_plumed.sh)"; exit 1; }
"$MLIAP_PY" -c "import torch, mace, cuequivariance_torch" || {
    echo "$MLIAP_PY cannot import torch, mace and cuequivariance_torch (env/setup_mliap_env.sh)"; exit 1; }

# MH1_FETCH: the foundation model, fetched and checked before the slow build (the
# export, below, is where it was).
if [ "$FETCH" = 1 ]; then
    MH1_MODEL="$LAMMPS_BUILD_DIR/mace-mh-1.model"
    echo "MACE-MH-1 (mace-mh-1.model) is distributed by its authors under the ASL licence (academic, non-commercial use; THIRD_PARTY.md)."
    echo "By setting MH1_FETCH=1 you accept that licence; this repository does not redistribute the model, it downloads it from $MH1_URL"
    if [ ! -f "$MH1_MODEL" ] || [ "$(sha256sum < "$MH1_MODEL" | cut -d' ' -f1)" != "$MH1_SHA256" ]; then
        mkdir -p "$LAMMPS_BUILD_DIR"
        rm -f "$MH1_MODEL.part"
        curl -L --fail -o "$MH1_MODEL.part" "$MH1_URL" || {
            rm -f "$MH1_MODEL.part"; echo "MH1_FETCH: the download of $MH1_URL failed; nothing kept"; exit 1; }
        GOT="$(sha256sum < "$MH1_MODEL.part" | cut -d' ' -f1)"
        if [ "$GOT" != "$MH1_SHA256" ]; then
            rm -f "$MH1_MODEL.part"
            echo "MH1_FETCH: the download has sha256 $GOT, not the pinned $MH1_SHA256 (the authors' release asset); refused, nothing kept"
            exit 1
        fi
        mv "$MH1_MODEL.part" "$MH1_MODEL"
    fi
    echo "MH1_FETCH: $MH1_MODEL, sha256 $MH1_SHA256 as pinned"
fi

# The build and its environment file (body not indented, to read as the source's).
if [ "$EXPORT_ONLY" != 1 ]; then

# BUILD_NOTES.md's cmake command, verbatim but for the paths. BUILD_MPI=OFF is required: fix
# plumed on an MPI-enabled LAMMPS aborts (the PLUMED kernel has no MPI), so the engine runs as
# one process. PLUMED_MODE=runtime: the kernel is found through $PLUMED_KERNEL.
mkdir -p "$LAMMPS_BUILD_DIR" && cd "$LAMMPS_BUILD_DIR"
PKG_CONFIG_PATH="$PLUMED_PREFIX/lib/pkgconfig" \
cmake "$LAMMPS_SRC/cmake" \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CXX_COMPILER="$LAMMPS_SRC/lib/kokkos/bin/nvcc_wrapper" \
  -D PKG_KOKKOS=ON -D Kokkos_ENABLE_CUDA=ON -D "Kokkos_ARCH_${KOKKOS_ARCH}=ON" \
  -D PKG_ML-IAP=ON -D PKG_ML-SNAP=ON -D PKG_PYTHON=ON -D MLIAP_ENABLE_PYTHON=ON \
  -D PKG_PLUMED=ON -D DOWNLOAD_PLUMED=OFF -D PLUMED_MODE=runtime \
  -D PYTHON_EXECUTABLE="$MLIAP_PY" \
  -D PKG_MANYBODY=ON -D PKG_EXTRA-FIX=ON \
  -D BUILD_MPI=OFF
make -j"$JOBS"
test -x "$LAMMPS_BUILD_DIR/lmp"
# Not in the source recipe: mliap unified and the export import the `lammps` package in
# $MLIAP_PY. The build is static (no install-python target), so the pure-Python package
# goes in from the source's python/ folder.
LAMMPS_VERSION_FILE="$LAMMPS_SRC/src/version.h" "$MLIAP_PY" -m pip install "$LAMMPS_SRC/python"
"$MLIAP_PY" -c "import lammps, lammps.mliap.mliap_unified_abc; print('lammps python package', lammps.__version__)"

# The runtime environment (env_mh1.sh), written for run/07_md.sh's ENV_SETUP. One torch in the
# process: the ML-IAP torch libraries first on LD_LIBRARY_PATH and preloaded, else the PLUMED
# kernel's RPATH loads a second torch and METATOMIC's backward crashes (docs/env_es.md).
TORCH_LIB="$("$MLIAP_PY" -c 'import torch, os; print(os.path.join(os.path.dirname(torch.__file__), "lib"))')"
SITE="$("$MLIAP_PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
MLIAP_PREFIX="$("$MLIAP_PY" -c 'import sys; print(sys.prefix)')"
NVIDIA_LIBS="$(find "$SITE/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib 2>/dev/null | sort | paste -sd: -)"
cat > "$LAMMPS_BUILD_DIR/env_lmp.sh" <<EOF
# The runtime environment of $LAMMPS_BUILD_DIR/lmp, written by env/build_lammps.sh
# (transcribed from the campaign's runtime environment script).
# The source first ran, on its cluster:
#   module purge; module load gcc/11.2.0; module load cuda/12.2.2
export PLUMED_KERNEL="$PLUMED_PREFIX/lib/libplumedKernel.so"
export MLIAPPY_PYTHON="$MLIAP_PY"
# Not in the source: the engine starts its embedded Python with no home, which then
# takes the prefix of the first python3 on PATH (docs/env_es.md); its own, explicitly.
# run/07_md.sh would derive the same from MLIAPPY_PYTHON. For the engine only: sourced
# into a shell, it breaks every other Python of that shell.
export PYTHONHOME="$MLIAP_PREFIX"
export LD_LIBRARY_PATH="$TORCH_LIB:${NVIDIA_LIBS:+$NVIDIA_LIBS:}$MLIAP_PREFIX/lib:$PLUMED_PREFIX/lib:\${LD_LIBRARY_PATH:-}"
export LD_PRELOAD="$TORCH_LIB/libc10.so:$TORCH_LIB/libc10_cuda.so:$TORCH_LIB/libtorch_cpu.so:$TORCH_LIB/libtorch_cuda.so:$TORCH_LIB/libtorch.so"
export OMP_NUM_THREADS=1
EOF
echo "built $LAMMPS_BUILD_DIR/lmp; its environment: $LAMMPS_BUILD_DIR/env_lmp.sh"
fi   # the build and its environment file

# The potential (export_mh1_models.sh): the cuEquivariance fp32 export of one head per call.
# --format mliap always converts to cuEquivariance; run it on a GPU node (a conversion without
# a GPU can bake in a slower path). MH1_MODEL, WHERE IT COMES FROM: the release asset
#   https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model
# (ASL licence); the campaign's copy has sha256
# a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47.
# run/07_md.sh accepts the potential whose sha256 its system.yaml names; to launch on another
# export, pass its sha256 as ENTROVAMP_POTENTIAL_SHA256 (docs/env_es.md).
if [ -n "${MH1_MODEL:-}" ]; then
    MLIAP_BIN="$(dirname "$MLIAP_PY")"
    TMP="$LAMMPS_BUILD_DIR/mh1_export_tmp"
    mkdir -p "$TMP"
    cp "$MH1_MODEL" "$TMP/mace-mh-1_${MH1_HEAD}_src.model"   # the original is only read
    sha256sum "$MH1_MODEL"
    (
    # shellcheck disable=SC1091
    source "$LAMMPS_BUILD_DIR/env_lmp.sh"
    "$MLIAP_BIN/mace_create_lammps_model" "$TMP/mace-mh-1_${MH1_HEAD}_src.model" \
        --head "$MH1_HEAD" --dtype float32 --format mliap
    )
    mv "$TMP/mace-mh-1_${MH1_HEAD}_src.model-mliap_lammps.pt" \
       "$LAMMPS_BUILD_DIR/mace-mh-1_${MH1_HEAD}-mliap_cueq_fp32.pt"
    rm -rf "$TMP"
    sha256sum "$LAMMPS_BUILD_DIR/mace-mh-1_${MH1_HEAD}-mliap_cueq_fp32.pt"
    echo "the campaign's file: sha256 in $HERE/../experiments/$MH1_SYSTEM/system.yaml (es.md.potential)"
    echo "to launch on this export: ENTROVAMP_POTENTIAL_SHA256=<the sha256 above> (docs/env_es.md)"
else
    echo "no MH1_MODEL: the potential is not exported; MH1_FETCH=1 downloads mace-mh-1.model (ASL licence) from $MH1_URL, or set MH1_MODEL to a copy of it"
fi
