#!/usr/bin/env bash
# Creates the EntroVAMP environment: the package, its test dependencies, and PLUMED with the
# metatomic module (env/build_plumed.sh), so training, export, deck-writing, the driver check
# and the enhanced-sampling analysis run under one interpreter. What ran: docs/env_es.md.
#
# torch is pinned to 2.6.0+cu124: metatomic-torch ships prebuilt libs per torch minor version,
# and the LAMMPS engine links a PLUMED kernel built on this torch. A pip constraints file then
# holds torch at its installed version for every later install. metatomic-torch and
# metatensor-torch are pinned to the versions the PLUMED build was verified with.
#
# INPUTS
#   ENTROVAMP_ENV            the conda prefix to create (default <repo>/.venv-entrovamp)
#   ENTROVAMP_TORCH_INDEX    the torch wheel index (default the cu124 index; "none": pip's;
#                            CPU-only is enough for the test suite, not for a production arm)
#   ENTROVAMP_TORCH_PIN      the torch requirement (default torch==2.6.0+cu124)
#   ENTROVAMP_METATOMIC_PIN  the metatomic-torch / metatensor-torch requirements
#   ENTROVAMP_SKIP_PLUMED=1  stop before the PLUMED build; everything but `plumed driver`
#                            works (README.md, "Install")
# OUTPUT: the prefix, whose bin/python and bin/plumed are ENTROVAMP_PY and ENTROVAMP_PLUMED.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${ENTROVAMP_ENV:-${REPO_ROOT}/.venv-entrovamp}"
TORCH_INDEX="${ENTROVAMP_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
TORCH_PIN="${ENTROVAMP_TORCH_PIN:-torch==2.6.0+cu124}"
METATOMIC_PIN="${ENTROVAMP_METATOMIC_PIN:-metatomic-torch==0.1.17 metatensor-torch==0.10.4}"

# conda-forge only: the caller's .condarc channels (`defaults`) can stop a non-interactive
# create on their terms of service (docs/env_es.md).
conda create -y -p "$ENV_PREFIX" -c conda-forge --override-channels python=3.12 \
    gxx_linux-64=13 gcc_linux-64=13 gfortran_linux-64=13 \
    make cmake pkg-config gsl fftw autoconf automake libtool curl
PY="$ENV_PREFIX/bin/python"
"$PY" -m pip install --upgrade pip

if [ "$TORCH_INDEX" != "none" ]; then
    "$PY" -m pip install --extra-index-url "$TORCH_INDEX" "$TORCH_PIN"
else
    "$PY" -m pip install torch
fi
PIP_CONSTRAINT="$ENV_PREFIX/entrovamp-constraints.txt"
"$PY" -c "import torch; print(f'torch=={torch.__version__}')" > "$PIP_CONSTRAINT"
export PIP_CONSTRAINT

# after torch, so that they pick the prebuilt libs of its minor version
# shellcheck disable=SC2086
"$PY" -m pip install $METATOMIC_PIN freud-analysis pyyaml
# `figures` is pypdf, which the figure tests import, and pypdfium2, which the notebook uses.
"$PY" -m pip install -e "${REPO_ROOT}[dev,figures]"

if [ "${ENTROVAMP_SKIP_PLUMED:-0}" != "1" ]; then
    ENTROVAMP_ENV="$ENV_PREFIX" bash "${REPO_ROOT}/env/build_plumed.sh"
fi

echo
echo "Created $ENV_PREFIX"
"$PY" -c "import torch, metatomic.torch as mt, freud; print(f'torch {torch.__version__}  metatomic-torch {mt.__version__}  freud {freud.__version__}  cuda: {torch.cuda.is_available()}')"
"$ENV_PREFIX/bin/plumed" config show 2>/dev/null | grep -iE "version short|metatomic" || echo "(plumed not built)"
echo "Use:  export ENTROVAMP_PY=$PY  ENTROVAMP_PLUMED=$ENV_PREFIX/bin/plumed"
