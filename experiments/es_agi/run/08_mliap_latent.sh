#!/usr/bin/env bash
# The latent campaign's inputs for a launch: its in-model ML-IAP file and its three decks.
#
#   bash run/08_mliap_latent.sh
#
# 1. scripts/build_feature_mliap.py -c configs/mliap_latent.yaml, under the engine's Python
#    (it needs mace-torch) with this repository's src/ on its PYTHONPATH, writes
#    _mliap_latent/mles_ml380mlp64.pt and its build manifest (.pt.json) from the potential,
#    the latent head (linked by run/01_fetch.sh) and the CVs' constants. One file serves
#    all three decks.
# 2. `entrovamp.cli deck -c configs/deck_<family>_latent.yaml` into _deck_latent/, from the
#    recorded basin anchors.
#
# ENVIRONMENT
#   ENTROVAMP_POTENTIAL  required: the ML-IAP export named in system.yaml es.md.potential; an
#                        export of your own with ENTROVAMP_POTENTIAL_SHA256 = its sha256
#   ENV_SETUP            the engine's environment script (as for run/07_md.sh); without it,
#                        MLIAPPY_PYTHON or the first python3 on PATH must import lammps, torch, mace
#   ENTROVAMP_PY         the package's interpreter for the decks (default: python)
#   MLIAP_OUT            the model file (default _mliap_latent/mles_ml380mlp64.pt)
#   ENTROVAMP_LATENT_HEAD  the head file, if not the run folder's
#
# Cost: about 30 s for the model, seconds for the decks.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=../../../scripts/es_launch.sh
source "$REPO/scripts/es_launch.sh"
CALLER="$PWD"
for v in ENTROVAMP_POTENTIAL ENV_SETUP MLIAP_OUT ENTROVAMP_LATENT_HEAD; do
    [ -z "${!v:-}" ] || export "$v=$(es_abs "${!v}")"
done
case "${ENTROVAMP_PY:-}" in */*) ENTROVAMP_PY="$(es_abs "$ENTROVAMP_PY")" ;; esac
cd "$HERE"
PY="${ENTROVAMP_PY:-python}"
[ -n "${ENTROVAMP_POTENTIAL:-}" ] || { echo "REFUSE: ENTROVAMP_POTENTIAL not set (this script's header)" >&2; exit 2; }
if [ -n "${ENV_SETUP:-}" ] && [ ! -f "$ENV_SETUP" ]; then
    echo "REFUSE: ENV_SETUP=$ENV_SETUP is not a file" >&2; exit 2
fi
es_engine_python
if [ -z "$ES_ENGINE_PY_PREFIX" ]; then
    echo "REFUSE: the engine's Python ${ES_ENGINE_PY:-<none>} (from $ES_ENGINE_PY_FROM)" \
         "cannot import lammps and torch (${ES_ENGINE_PY_ERROR:-it stopped}): set" \
         "MLIAPPY_PYTHON in ENV_SETUP (docs/env_es.md)" >&2
    exit 2
fi

echo "== the in-model ML-IAP file (engine Python $ES_ENGINE_PY)"
args=(-c configs/mliap_latent.yaml --potential "$ENTROVAMP_POTENTIAL")
[ -z "${ENTROVAMP_POTENTIAL_SHA256:-}" ] || args+=(--potential-sha256 "$ENTROVAMP_POTENTIAL_SHA256")
[ -z "${MLIAP_OUT:-}" ] || args+=(--out "$MLIAP_OUT")
[ -z "${ENTROVAMP_LATENT_HEAD:-}" ] || args+=(--head "$ENTROVAMP_LATENT_HEAD")
(
    es_engine_environment
    if [ -n "$ES_ENGINE_PYTHONHOME" ]; then export PYTHONHOME="$ES_ENGINE_PYTHONHOME"; fi
    export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"
    exec "$ES_ENGINE_PY" "$REPO/scripts/build_feature_mliap.py" "${args[@]}"
)

for flavour in halpha path_hcp path_cubic; do
    "$PY" -m entrovamp.cli deck -c "configs/deck_${flavour}_latent.yaml" > /dev/null
done
echo "08_mliap_latent: the three latent decks are in _deck_latent/ (from the recorded anchors), not compared with the paper's, whose runs are not released"
