#!/usr/bin/env bash
# Build PLUMED 2.10.0 with the metatomic module into an existing conda prefix.
# A source build: conda-forge's plumed-metatomic requires libtorch >= 2.7.1, above the pinned
# torch 2.6.0. The official tarball, configured with --enable-modules=+metatomic against the
# torch and metatomic wheels of the same prefix. What ran, and when: docs/env_es.md.
#
# Three traps of the recipe's first build (trap 0, a foreign activated environment, is handled below):
#   1. LIBRARY_PATH / LD_LIBRARY_PATH are assigned, not appended: an HPC module's NVHPC
#      libgomp.so.1 ahead on them breaks the link of `plumed`, whose link rule ignores
#      LDFLAGS, so ld falls back to LIBRARY_PATH.
#   2. The GIL patch (plumed_metatomic_gil.patch): without it METATOMIC's backward crashes
#      under LAMMPS's embedded Python ("The autograd engine was called while holding the
#      GIL"). The patch releases the GIL around backward() when it is held, through dlsym,
#      so this PLUMED needs no libpython at link time.
# Three link-time facts: the C++ ABI follows the torch wheel's (torch.compiled_with_cxx11_abi());
# libtorch_cuda links only with every site-packages/nvidia/*/lib on -L/-rpath and
# -Wl,--allow-shlib-undefined; the prefix's include/ and lib/ go on CPPFLAGS/LDFLAGS, or GSL
# and FFTW are not found.
#
# INPUTS
#   ENTROVAMP_ENV     the absolute conda prefix that already holds torch and metatomic
#   PLUMED_TARBALL    optional: a local plumed-<version>.tgz, which skips the download
#   PLUMED_VERSION    default 2.10.0
#   PLUMED_SHA256     the tarball's sha256; the default is that of the GitHub release asset
#                     https://github.com/plumed/plumed2/releases/download/v2.10.0/plumed-2.10.0.tgz
#                     as this recipe downloaded it (not a checksum PLUMED publishes)
#   PLUMED_BUILD_DIR  the build folder (default <prefix>/../<prefix name>_plumed_build)
#   JOBS              make's parallelism (default 16)
# OUTPUT: PLUMED installed into ENTROVAMP_ENV (bin/plumed, lib/libplumedKernel.so).
#
# Usage:  ENTROVAMP_ENV=/absolute/path/to/prefix bash env/build_plumed.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
: "${ENTROVAMP_ENV:?set ENTROVAMP_ENV to the conda prefix that already holds torch and metatomic}"
P="$ENTROVAMP_ENV"
# autoconf refuses a relative --prefix; refuse it before anything runs.
case "$P" in
    /*) ;;
    *) echo "ENTROVAMP_ENV must be an absolute path, got: $P"; exit 1;;
esac
PY="$P/bin/python"
PLUMED_VERSION="${PLUMED_VERSION:-2.10.0}"
PLUMED_SHA256="${PLUMED_SHA256:-5aaf718ac530a1c8df6e0644c22acc84ad4202778106a1d584477057775f2995}"
BUILD_DIR="${PLUMED_BUILD_DIR:-$P/../$(basename "$P")_plumed_build}"
JOBS="${JOBS:-16}"

"$PY" -c "import torch, metatomic.torch, metatensor.torch" || {
    echo "torch/metatomic/metatensor must be installed in $P first (env/setup_env.sh does that)"; exit 1; }

TORCH_DIR="$("$PY" -c 'import torch, os; print(os.path.dirname(torch.__file__))')"
TORCH_MINOR="$("$PY" -c 'import torch; v=torch.__version__.split("+")[0].split("."); print(f"{v[0]}.{v[1]}")')"
CXX11_ABI="$("$PY" -c 'import torch; print(int(torch.compiled_with_cxx11_abi()))')"
SITE="$("$PY" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')"
MT_CORE="$SITE/metatensor"
MA_DIR="$SITE/metatomic/torch/torch-$TORCH_MINOR"
# metatensor-torch 0.10's layout, else older releases' metatensor/torch/torch-X.Y.
MT_DIR="$SITE/metatensor_torch/torch-$TORCH_MINOR"
[ -d "$MT_DIR" ] || MT_DIR="$SITE/metatensor/torch/torch-$TORCH_MINOR"
for d in "$TORCH_DIR/lib" "$MT_DIR/lib" "$MA_DIR/lib" "$MT_CORE/lib"; do
    test -d "$d" || { echo "missing $d -- the wheel layout is not what this recipe expects"; exit 1; }
done
NVIDIA_LIB_DIRS="$(find "$SITE/nvidia" -mindepth 2 -maxdepth 2 -type d -name lib 2>/dev/null | sort)"

LIB_DIRS="$P/lib $TORCH_DIR/lib $MT_CORE/lib $MT_DIR/lib $MA_DIR/lib $NVIDIA_LIB_DIRS"
LIB_COLON=""
LINK_FLAGS=""
for d in $LIB_DIRS; do
    LIB_COLON="${LIB_COLON:+$LIB_COLON:}$d"
    LINK_FLAGS="$LINK_FLAGS -L$d -Wl,-rpath,$d"
done

# Trap 0: another activated conda env's compilers, flags and include paths would reach
# configure and give the installed plumed an RPATH into that env. Scrub them, then name this
# prefix's compilers.
for v in CC CXX FC F77 F90 F95 CPP LD AR AS NM RANLIB STRIP OBJCOPY OBJDUMP READELF \
         CPATH C_INCLUDE_PATH CPLUS_INCLUDE_PATH \
         GCC GXX GFORTRAN GCC_AR GCC_NM GCC_RANLIB CXXFILT ELFEDIT ADDR2LINE SIZE STRINGS GPROF \
         CFLAGS CXXFLAGS CPPFLAGS FFLAGS FCFLAGS FORTRANFLAGS LDFLAGS LDFLAGS_LD \
         DEBUG_CFLAGS DEBUG_CXXFLAGS DEBUG_CPPFLAGS DEBUG_FFLAGS DEBUG_FORTRANFLAGS \
         CC_FOR_BUILD CXX_FOR_BUILD CPP_FOR_BUILD FC_FOR_BUILD \
         CMAKE_ARGS CMAKE_PREFIX_PATH CONDA_BUILD_SYSROOT; do
    unset "$v"
done
export CONDA_PREFIX="$P"

# Trap 1: assign, do not append (see header).
export LIBRARY_PATH="$LIB_COLON"
export LD_LIBRARY_PATH="$LIB_COLON"
export PKG_CONFIG_PATH="$P/lib/pkgconfig"
export CPPFLAGS="-I$P/include -I$TORCH_DIR/include -I$TORCH_DIR/include/torch/csrc/api/include -I$MT_CORE/include -I$MT_DIR/include -I$MA_DIR/include -D_GLIBCXX_USE_CXX11_ABI=$CXX11_ABI"
export LDFLAGS="$LINK_FLAGS -Wl,--allow-shlib-undefined"
export PATH="$P/bin:$PATH"
export CC="$P/bin/x86_64-conda-linux-gnu-gcc"
export CXX="$P/bin/x86_64-conda-linux-gnu-g++"
export FC="$P/bin/x86_64-conda-linux-gnu-gfortran"
for c in "$CC" "$CXX" "$FC"; do
    test -x "$c" || { echo "missing $c -- env/setup_env.sh installs the compilers into the prefix"; exit 1; }
done

mkdir -p "$BUILD_DIR" && cd "$BUILD_DIR"
TARBALL="plumed-$PLUMED_VERSION.tgz"
if [ ! -f "$TARBALL" ]; then
    # A temporary name until the copy succeeds; -f makes an HTTP error a failure, not a saved page.
    if [ -n "${PLUMED_TARBALL:-}" ]; then
        cp "$PLUMED_TARBALL" "$TARBALL.part"
    else
        curl -fL -o "$TARBALL.part" "https://github.com/plumed/plumed2/releases/download/v$PLUMED_VERSION/$TARBALL"
    fi
    mv "$TARBALL.part" "$TARBALL"
fi
echo "$PLUMED_SHA256  $TARBALL" | sha256sum -c - || {
    echo "$TARBALL does not match PLUMED_SHA256 (see the header); delete it or set PLUMED_SHA256"; exit 1; }
rm -rf "plumed-$PLUMED_VERSION" && tar xzf "$TARBALL" && cd "plumed-$PLUMED_VERSION"

# Trap 2: the GIL patch, applied before configure so the rebuild is the build.
patch -p1 < "$HERE/plumed_metatomic_gil.patch"

# CFLAGS without -g (autoconf's default is "-g -O2"): the engine links libplumedWrapper.a with
# the system ld, which may not read the compressed debug sections this prefix's binutils
# writes (docs/env_es.md).
./configure --prefix="$P" --enable-modules=+metatomic --enable-libtorch --enable-libmetatomic \
    --enable-mpi=no --enable-shared \
    CFLAGS="-O2" CXXFLAGS="-O2 -std=c++17"
# configure only warns when it cannot enable libtorch/libmetatomic; stop here, before make.
for flag in __PLUMED_HAS_LIBTORCH __PLUMED_HAS_LIBMETATOMIC; do
    grep -q -- "-D$flag" Makefile.conf || { echo "configure did not enable $flag -- see config.log"; exit 1; }
done
make -j"$JOBS"
make install
# The archive the engine links must carry no debug sections (CFLAGS above); readelf's output
# is captured first, so a failed read stops here.
READELF="$P/bin/x86_64-conda-linux-gnu-readelf"
test -x "$READELF" || { echo "missing $READELF -- env/setup_env.sh installs binutils into the prefix"; exit 1; }
SECTIONS="$("$READELF" -S -W "$P/lib/libplumedWrapper.a")" || {
    echo "$READELF could not read $P/lib/libplumedWrapper.a"; exit 1; }
# section-header lines only: the archive's path, also printed, may contain ".text" or ".debug_"
printf '%s\n' "$SECTIONS" | grep -Eq '^[[:space:]]*\[ *[0-9]+\] \.text' || {
    echo "no .text section listed for $P/lib/libplumedWrapper.a: readelf output not understood"; exit 1; }
if printf '%s\n' "$SECTIONS" | grep -Eq '^[[:space:]]*\[ *[0-9]+\] \.debug_'; then
    echo "$P/lib/libplumedWrapper.a carries debug sections: an older ld cannot link it (see CFLAGS)"; exit 1
fi

# The installed binary with no LD_LIBRARY_PATH, as a user runs it: a missing RPATH fails here.
CONFIG="$(env -u LD_LIBRARY_PATH -u LIBRARY_PATH "$P/bin/plumed" config show)" \
    || { echo "installed plumed does not run without LD_LIBRARY_PATH -- check its RPATH"; exit 1; }
for want in "module metatomic on" "has libtorch on" "has libmetatomic on"; do
    printf '%s\n' "$CONFIG" | grep -q "$want" || { echo "built plumed lacks: $want"; exit 1; }
done
echo "PLUMED $PLUMED_VERSION with metatomic installed into $P"
