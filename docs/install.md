# Install

This page holds the installation of the package: the supported conda route, the `pip`
route, what each needs of the machine, and where the MD engine of the enhanced sampling
comes from. The short form is in the top `README.md`, "Install".

## The supported route: `env/setup_env.sh`

```bash
git clone https://github.com/AM3GroupHub/EntroVAMP.git && cd EntroVAMP
bash env/setup_env.sh                  # conda env, a driver-matching torch, PLUMED
conda activate ./.venv-entrovamp       # or "$ENTROVAMP_ENV", if you set it
pytest tests/test_*.py                 # check the install: a few minutes on CPU, no download
```

The whole suite, its folders and its skips: `docs/testing.md`.

`env/setup_env.sh` is the supported route. It installs torch 2.6.0 (the CUDA 12.4
wheel), then metatomic-torch 0.1.17, metatensor-torch 0.10.4 and freud, then the
package with its `dev` and `figures` extras, and builds PLUMED with the
metatomic module into the same environment (`docs/env_es.md`). Override the location
with `ENTROVAMP_ENV`, the wheel with `ENTROVAMP_TORCH_INDEX` / `ENTROVAMP_TORCH_PIN`, and
the metatomic pin with `ENTROVAMP_METATOMIC_PIN`. The environment it creates is a conda
environment with Python 3.12, from conda-forge only (`env/setup_env.sh`).

`ENTROVAMP_SKIP_PLUMED=1` skips the PLUMED source build (`env/setup_env.sh`). Nothing in
the quick start needs PLUMED, and neither does writing the enhanced-sampling decks
(`entrovamp deck`, `entrovamp plumed`); running them, or an exported CV, through
`plumed driver` does, and with the data root set the `plumed driver` tests fail without
it. Leave the variable out for those.

`env/setup_env.sh` needs `conda` and network access to conda-forge, PyPI,
`download.pytorch.org` and GitHub, and about 8 GB for the environment and its PLUMED
build plus a few GB of pip and conda caches; on a cluster with a
small home quota point `PIP_CACHE_DIR`, `CONDA_PKGS_DIRS` and `TMPDIR` off your home
first (`docs/env_es.md`, "Machine requirements and cost").

## Without conda: `pip`

Take a Python 3.12 (`pyproject.toml`'s `requires-python` is `>=3.12`, but 3.12 is the
only one this route has been run with), install torch first, the same way, then the
`test` extra:

```bash
python3.12 -m venv .venv && . .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cu124 torch==2.6.0+cu124
pip install -e ".[test]"
```

On a machine without a GPU the CPU wheel of the same version does instead
(`pip install --index-url https://download.pytorch.org/whl/cpu torch==2.6.0`).

The `test` extra is `dev` (pytest), `figures` (pypdf, pypdfium2) and `es` (freud and the
metatomic-torch and metatensor-torch versions `env/setup_env.sh` pins), which is what
`pytest -m "not slow"` needs to collect every test and pass on a bare clone. torch
comes first because metatomic-torch and metatensor-torch ship prebuilt libraries per
torch minor version. This route leaves out PLUMED (no test skips for want of it on a bare clone;
with the data root set, the `plumed driver` tests fail without a `plumed` binary:
`docs/testing.md`). A torch that pip chooses by itself may not match the machine's CUDA driver:
on an older driver that build falls back to CPU, or refuses to initialize at all, which
is why `env/setup_env.sh` pins the wheel and prints `torch.cuda.is_available()` when it
finishes.

`env/requirements-lock.txt` lists the exact versions of the environment the test suites
passed in (its `pip freeze`, less the package itself, `packaging`, a local build there, and
one unused package; `pypdfium2`, of the `figures` extra, was not installed there and is not
pinned; the torch line is the CUDA 12.4 wheel). To install against those
versions, torch first as above, then `pip install -c env/requirements-lock.txt -e ".[dev,figures]"`.

## The figures

The figures need the `figures` extra (pypdf, pypdfium2), which `env/setup_env.sh`
installs: without it the two figures that place a committed schematic stop, and the
notebook runs and writes every file but shows no figure inline. The notebook also needs a
Jupyter front end, which no extra installs:

```bash
pip install -e ".[figures]" jupyterlab
```

The fonts a figure is drawn in, and what happens without them: `docs/figures.md`,
"Fonts and build".

## The MD engine of the enhanced sampling

The MD engine of the enhanced-sampling launch step is not in this environment:
`env/setup_mliap_env.sh` and `env/build_lammps.sh` build it and the Python it embeds,
and `MH1_FETCH=1` makes `env/build_lammps.sh` download the MACE-MH-1 potential from its
authors and export it (`docs/env_es.md`, "The MD engine"). Each script's header lists its
inputs; `docs/env_es.md` has what ran, on which machine, and what remains unverified.
