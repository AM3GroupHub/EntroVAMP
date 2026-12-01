#!/usr/bin/env bash
# Creates the Python environment the MD engine embeds (MLIAP_PY of env/build_lammps.sh): the
# interpreter `pair_style mliap unified` runs MACE-MH-1 in, and that exports the potential.
# It is not the package's environment (env/setup_env.sh). It pins the versions of the
# campaign's ML-IAP environment, which was built by hand. What ran: docs/env_es.md.
#
# A conda prefix, not a venv: the engine's check refuses a venv's interpreter as
# MLIAPPY_PYTHON (its sys.prefix holds no standard library). The `lammps` package that mliap
# unified imports is not installed here: env/build_lammps.sh installs it from the engine's
# source after the build.
#
# Usage:  MLIAP_ENV=/absolute/path/to/prefix bash env/setup_mliap_env.sh
#         then MLIAP_PY=$MLIAP_ENV/bin/python for env/build_lammps.sh
# Also read: ENTROVAMP_TORCH_INDEX (the torch wheel index, default the cu124 index) and
# ENTROVAMP_TORCH_PIN (the torch requirement, default torch==2.6.0+cu124).
set -euo pipefail

: "${MLIAP_ENV:?set MLIAP_ENV to an absolute path for the new conda prefix}"
case "$MLIAP_ENV" in
    /*) ;;
    *) echo "MLIAP_ENV must be an absolute path, got: $MLIAP_ENV"; exit 1;;
esac
TORCH_INDEX="${ENTROVAMP_TORCH_INDEX:-https://download.pytorch.org/whl/cu124}"
TORCH_PIN="${ENTROVAMP_TORCH_PIN:-torch==2.6.0+cu124}"

# conda-forge only, as in env/setup_env.sh (which says why).
conda create -y -p "$MLIAP_ENV" -c conda-forge --override-channels python=3.12.12
PY="$MLIAP_ENV/bin/python"
"$PY" -m pip install --upgrade pip
"$PY" -m pip install --extra-index-url "$TORCH_INDEX" "$TORCH_PIN"
PIP_CONSTRAINT="$MLIAP_ENV/mliap-constraints.txt"
"$PY" -c "import torch; print(f'torch=={torch.__version__}')" > "$PIP_CONSTRAINT"
export PIP_CONSTRAINT
# Three calls in the campaign's order, not one: mace-torch 0.3.16 declares e3nn==0.4.4, so a
# single resolve is refused; pip reports the e3nn conflict and installs anyway.
"$PY" -m pip install mace-torch==0.3.16
"$PY" -m pip install e3nn==0.5.1
"$PY" -m pip install cuequivariance==0.9.1 cuequivariance-torch==0.9.1 \
    cuequivariance-ops-torch-cu12==0.9.1 cupy-cuda12x==13.6.0 cython==3.2.4
# The four of the campaign's environment nothing above pins: cuBLAS (in the potential's GPU
# path; pip reports torch's declared 12.4.5.8 and installs anyway), numpy, ase, matscipy.
"$PY" -m pip install nvidia-cublas-cu12==12.9.2.10 numpy==2.4.1 ase==3.27.0 matscipy==1.2.0

echo
echo "Created $MLIAP_ENV"
"$PY" -c "import torch, mace, cuequivariance_torch, cupy, e3nn; from mace import __version__ as mv; print(f'torch {torch.__version__}  mace-torch {mv}  cuequivariance-torch {cuequivariance_torch.__version__}  e3nn {e3nn.__version__}  cupy {cupy.__version__}')"
echo "Use:  MLIAP_PY=$PY bash env/build_lammps.sh   (see its header)"
