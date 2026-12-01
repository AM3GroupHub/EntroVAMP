# Enhanced-sampling environment

## For a user: the four steps

What a launch of `experiments/es_agi/run/07_md.sh`
needs, in order; the experiment's `run/reproduce.sh --check` names what is still missing.

1. The package environment, with PLUMED and its metatomic module:
   `bash env/setup_env.sh` (`ENTROVAMP_ENV=/abs/prefix` chooses where), then
   `conda activate ./.venv-entrovamp` (or that prefix).
2. The engine's Python, the interpreter the MD engine embeds for MACE-MH-1 (a conda prefix,
   not a venv): `MLIAP_ENV=/abs/mliap-prefix bash env/setup_mliap_env.sh`.
3. The engine and the potential, in one call (the export should run on a GPU node; the
   build alone needs none), with `nvcc` 12.2+, `g++` 10.4+ (not 11.0.x) and `cmake` 3.22+
   on `PATH`, and a LAMMPS checkout made by the two `git` lines of the header of
   `env/build_lammps.sh`:
   `LAMMPS_SRC=<the checkout> LAMMPS_BUILD_DIR=<an empty folder outside the repository> MLIAP_PY=/abs/mliap-prefix/bin/python PLUMED_PREFIX=<the prefix of step 1> MH1_FETCH=1 bash env/build_lammps.sh`.
   `MH1_FETCH=1` downloads MACE-MH-1 from its authors (setting it accepts the ASL licence),
   checks its sha256 and exports the AgI head, `matpes_r2scan`. The build folder then holds
   `lmp`, `env_lmp.sh` and `mace-mh-1_matpes_r2scan-mliap_cueq_fp32.pt`.
4. The variables the launch reads, `<build>` being that folder:
   `export ENTROVAMP_LMP=<build>/lmp`,
   `export ENTROVAMP_POTENTIAL=<build>/mace-mh-1_matpes_r2scan-mliap_cueq_fp32.pt` and
   `export ENV_SETUP=<build>/env_lmp.sh`. `ENV_SETUP` is a file
   the launch sources for the engine only: the `env_lmp.sh` the build wrote sets
   `PLUMED_KERNEL`, `LD_LIBRARY_PATH`, `LD_PRELOAD` and `MLIAPPY_PYTHON`, the engine's
   Python of step 2 (and its `PYTHONHOME`); the launch refuses an `ENV_SETUP` whose
   interpreter cannot import `lammps` and `torch` ("The engine's Python", below).

The rest of this page says what each piece is.

## One environment

One environment does all of it but the MD engine. `env/setup_env.sh` builds the
repository's environment with PLUMED 2.10.0 and its metatomic module compiled in, so
training, export, the PLUMED deck, the `plumed driver` check and the enhanced-sampling
analysis run under one interpreter (`$ENTROVAMP_PY`) and one `plumed` (`$ENTROVAMP_PLUMED`).

## Environment contents

| piece | reason |
| --- | --- |
| PLUMED 2.10.0 built with the `METATOMIC` action | loads the exported `.pt` and applies the bias |
| `metatomic-torch` + `metatensor-torch`, pinned to the versions that PLUMED was built against | the model format that action reads |
| torch 2.6.0+cu124 | metatomic ships prebuilt libs per torch minor, and the LAMMPS build that ran the production arms links a PLUMED kernel built on this torch |
| `freud` | a-CNA and Steinhardt order parameters for the analysis layer |

`env/setup_env.sh` writes a pip constraints file with torch's exact version once torch is
in, so that nothing installed later (metatomic, lightning) can move it; a newer
metatomic-torch may drop torch 2.6 from its prebuilt libraries.

The biased MD needs more than this: a LAMMPS with Kokkos, ML-IAP (for the MACE-MH-1
potential) and PLUMED, and the potential itself: see "The MD engine" below.

## Building it

```sh
bash env/setup_env.sh           # ENTROVAMP_ENV=/abs/prefix to choose where
```

`env/setup_env.sh` installs the package and its dependencies, then calls
`env/build_plumed.sh` for the PLUMED source build (`ENTROVAMP_SKIP_PLUMED=1` stops
before it; everything but `plumed driver` still works). A source build rather than
conda-forge's `plumed-metatomic`, because that package requires libtorch >= 2.7.1.

The script guards against three traps. Its "Trap 0":
the compilers, flags and include paths of another activated conda environment reach
configure and give the installed `plumed` an RPATH into that environment, so the script
unsets them and names its own prefix's compilers. The other two:

1. `LIBRARY_PATH` / `LD_LIBRARY_PATH` are overwritten, not appended. A login node's
   shell profile auto-loads HPC modules that put an NVHPC/PGI `libgomp.so.1` ahead on
   `LD_LIBRARY_PATH`; the `plumed` command's link rule does not use `$(LDFLAGS)`, so
   `ld` falls back to those paths, picks the wrong `libgomp` up through
   `libplumedKernel.so`'s `-fopenmp`, and fails with a cascade of misleading
   "undefined reference" errors. gcc and ld consult `LIBRARY_PATH` even when a Makefile
   omits `-L`, which fixes the link without touching PLUMED.
2. The GIL patch (`env/plumed_metatomic_gil.patch`). Without it, any run that needs a
   CV gradient (METAD on a METATOMIC CV) crashes inside
   `MetatomicPlumedAction::apply()` with "The autograd engine was called while holding
   the GIL": LAMMPS's embedded `mliappy` interpreter leaves the GIL held when PLUMED's
   post-force callback runs. The patch's guard releases the GIL only if the calling
   thread holds it, resolving the three CPython symbols through `dlsym` (this PLUMED has
   no Python support configured, so no link-time `libpython`); if nothing has
   initialised Python in the process the guard is a no-op.

Three smaller facts the script handles: the C++ ABI must match the torch
wheel's (`torch.compiled_with_cxx11_abi()` is False for the PyPI 2.6 wheels; with the
compiler's default new ABI every libtorch configure check fails on `std::string`-mangled
symbols that do exist); with `-Wl,--allow-shlib-undefined` the NCCL symbols stay
unresolved until run time, and a single-process CV evaluation never calls them; and
when configure cannot enable libtorch or libmetatomic it only warns, then builds a PLUMED
whose METATOMIC action refuses to run, which is why the script checks the result.
`CPATH`, `C_INCLUDE_PATH` and `CPLUS_INCLUDE_PATH` are scrubbed, because HPC modules put
other headers there, searched before gcc's own system folders.
`tests/es/test_env_recipe.py` holds the recipe to both traps, statically: both library
paths assigned and never appended, and the committed patch applied before configure.

A GPU wheel must match the node's driver. `env/setup_env.sh` pins
`torch 2.6.0+cu124`, which initializes on driver 570.x (CUDA 12.8); an unpinned
install resolves a cu130 wheel that this driver cannot initialize.

### Machine requirements and cost

* `conda` on `PATH`; the create uses `--override-channels` and solves from conda-forge alone;
* network access to conda-forge, PyPI, `download.pytorch.org` and GitHub (the PLUMED
  tarball). No compiler of the machine's: the prefix brings conda-forge's GCC 13;
* space: the prefix 7.0 GB and the PLUMED build folder beside it 829 MB, plus the pip and
  conda caches (2.6 and 1.3 GB), which default to your home: on a cluster with a small home
  quota point `PIP_CACHE_DIR`, `CONDA_PKGS_DIRS` and `TMPDIR` elsewhere first;
* time: about an hour, most of it downloads and PLUMED's compile (`JOBS` sets its `make -j`).

Check a build with `scripts/check_plumed_export.py`, under the environment's own
interpreter and `plumed`: it exports a CV, reloads it through `load_atomistic_model`,
writes a deck and runs `plumed driver` over `--frames` frames, printing PASS or FAIL per step.

```sh
PYTHONPATH=src $ENTROVAMP_PY scripts/check_plumed_export.py \
    --checkpoint /path/to/best.ckpt --symbol Ag --n-states 4 \
    --structure  /path/to/frame.npz --out-dir /path/to/scratch \
    --plumed     $ENTROVAMP_PLUMED --frames 3 --device cpu
```

## The MD engine

`experiments/es_agi/run/07_md.sh <family>_s<N>` launches one AgI metadynamics run with
the repository's deck and CV files. It needs an engine and a potential that this
repository does not ship:

| piece | source |
| --- | --- |
| LAMMPS 10 Dec 2025 (develop), Kokkos 5.0.0 on CUDA, ML-IAP + PYTHON (`mliap unified`), PLUMED at runtime, `BUILD_MPI=OFF` | `env/build_lammps.sh`, transcribed from the campaign's build notes |
| the Python the engine embeds (`MLIAP_PY`: Python 3.12, torch 2.6.0+cu124, mace-torch 0.3.16, cuEquivariance 0.9.1, e3nn 0.5.1) | `env/setup_mliap_env.sh` (a conda prefix, versions pinned); `env/build_lammps.sh` installs the engine's `lammps` package into it |
| the engine's runtime environment (`PLUMED_KERNEL`, `MLIAPPY_PYTHON`, `PYTHONHOME`, one torch in the process) | `env_lmp.sh`, written by `env/build_lammps.sh` beside the binary; `07_md.sh` sources it as `ENV_SETUP` |
| the PLUMED kernel (2.10.0, metatomic module, GIL patch, torch 2.6.0) | `env/build_plumed.sh` (above) |
| the potential: MACE-MH-1, ML-IAP cuEquivariance fp32 export, head `matpes_r2scan` | the last section of `env/build_lammps.sh` (`MH1_HEAD`); not shipped; `experiments/es_agi/system.yaml` names the file by sha256 (`es.md.potential`), which `07_md.sh` checks. The recipe's export wrote the campaign file byte for byte |
| the foundation model the export starts from, `mace-mh-1.model` | the asset of that name in the release `mace_mh_1` of mace-foundations, `https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model`, ASL licence; sha256 `a522eb7f59c78799...`, 59 208 139 bytes; not shipped |
| the latent CV's in-model ML-IAP file `mles_ml380mlp64.pt` | built by `experiments/es_agi/run/08_mliap_latent.sh` from the potential export and the latent head; not shipped, and not to be shipped: it contains the MACE-MH-1 weights (ASL) |

Four facts about this engine that a build must keep:

1. `BUILD_MPI=OFF`, and one process per run with no `mpirun`: the PLUMED kernel has no
   MPI, and `fix plumed` on an MPI-enabled LAMMPS aborts.
2. `pair_style mliap unified <model> no` (`ghostneigh=no`; `yes` crashes the Kokkos
   unified `compute_forces`), `atom_modify map yes` before `read_data`.
3. `fix plumed` before `fix npt`, so the barostat sees the bias virial.
4. One torch in the process (the ML-IAP environment's torch libraries first on
   `LD_LIBRARY_PATH` and preloaded), and the PLUMED kernel's GIL patch: without it
   METATOMIC's backward pass crashes with "The autograd engine was called while holding
   the GIL".

### The engine's Python

The engine links the ML-IAP environment's `libpython` and starts its embedded Python
(for `pair_style mliap unified`) with no program name and no home (LAMMPS
`src/PYTHON/python_impl.cpp`). CPython then takes as `sys.prefix` the folder of the
first `python3` on `PATH` that has a standard library of the same version beside it,
and falls back to the build-time prefix only when there is none. With the package
environment's `bin/` first on `PATH`, as for every other command of the experiments,
that prefix is the package environment, which has no `lammps` module: the engine stops
loading the potential with `ModuleNotFoundError: No module named 'lammps'`, after the
run folder was staged. Nothing in the engine reads `MLIAPPY_PYTHON` (the binary holds
no such string); the launch scripts do.

So the launch step (`experiments/es_agi/run/07_md.sh`, through `scripts/es_launch.sh`)
builds the
engine's environment themselves, the same way for a check before staging and for the
launch:

1. the caller's `PYTHONHOME`, `PYTHONPATH` and `VIRTUAL_ENV` are dropped (they belong
   to the caller's interpreter), then `ENV_SETUP` is sourced, with `set +u` (an
   environment script may read unset variables). `PATH` is passed on unchanged. An
   `ENV_SETUP` that stops the shell it is sourced in (`exit`, or `set -e` and a command
   that fails) is refused in one line;
2. the engine's Python is: `PYTHONHOME` if `ENV_SETUP` sets it (checked with
   `MLIAPPY_PYTHON`, or `$PYTHONHOME/bin/python3`); else `MLIAPPY_PYTHON` (from
   `ENV_SETUP`, or exported by the caller), and
   `PYTHONHOME` is exported as that interpreter's `sys.prefix`; with neither, the
   engine's own default, the first `python3` on that `PATH`, checked but not overridden
   (an engine whose `PATH` has no `python3` of its version would fall back to its
   build-time prefix, which the check does not see: it may then refuse a setup that
   would have run; set `MLIAPPY_PYTHON`);
3. that interpreter, under that `PYTHONHOME` and `ENV_SETUP`'s `PYTHONPATH`, must
   import `lammps` and `torch`, and be of the version of the `libpython` the engine
   links (read with `readelf -d`; not checked when that cannot be read), or the launch
   is refused before anything is staged, in a dry run too, with one line naming the
   interpreter and what to set;
4. `launch.json` records it: `engine_python` (`interpreter`, `from`, `pythonhome`,
   `sys_prefix`, `version`, `engine_links`, and `caller_variables_dropped`: which of
   the three names the caller had set, names only) and `launch_code_sha256` (the script
   and `scripts/es_launch.sh`).

`ENV_SETUP` is therefore sourced in a dry run too (in a subshell, for the check); it is
never sourced for the package's interpreter. The campaign's environment script exports
`MLIAPPY_PYTHON` and no `PYTHONHOME`; `env_lmp.sh`, as `env/build_lammps.sh` now writes
it, exports both, the same prefix. A venv's interpreter is not a valid `MLIAPPY_PYTHON`
(its `sys.prefix` holds no standard library); the check refuses it.

The latent campaign's launch step (`experiments/es_agi/run/09_md_latent.sh`, through the
same `scripts/es_launch.sh`) adds three variables to the engine's environment after
`ENV_SETUP`: `MLES_DECK`, `MLES_DT_PS`, and the repository's `src/` in front of
`PYTHONPATH`, because its in-model ML-IAP file pickles references to this package's
classes; the engine's Python must therefore also import `mace-torch` and the package's
dependencies, which the step checks before staging (`run/08_mliap_latent.sh` builds that
file under the same Python).

The potential's checksum names one file: the campaign's export, the file every run's
log names. `07_md.sh` is STRICT by default and refuses any other file. To run on an export of your own, opt in explicitly:

```sh
ENTROVAMP_POTENTIAL=/abs/path/my_export.pt \
ENTROVAMP_POTENTIAL_SHA256="$(sha256sum /abs/path/my_export.pt | cut -d' ' -f1)" \
    bash experiments/es_agi/run/07_md.sh halpha_s1
```

The launcher then accepts exactly the file with that checksum (a value that does not
match the file is refused), prints one warning line that this is not the campaign's
potential, and `launch.json` records `potential_is_campaigns: false` with both hashes
(`potential_sha256`, `campaign_potential_sha256`). Such a run is the campaign's
protocol on a different potential file, not the campaign's run; a comparison against
the paper's runs should use the paper's file.

## Package versions, measured across environments

| package | version |
| --- | --- |
| torch | 2.6.0+cu124 |
| metatomic-torch | 0.1.17 |
| PLUMED | 2.10.0, `module metatomic on` |
| freud | 3.6.1 |
| Python | 3.12 |

A CV exported under torch 2.5.1 or 2.12.1 loads and gives the same value under 2.6.0, and
the PLUMED binaries of both torch builds run its forward and backward loops; on the CPU
two builds agree to 1 ulp, and on the GPU one build varies by about 1 ulp from run to run.
metatomic-torch warns on every run that the `features` output name is deprecated
(`entrovamp.cv.export.OUTPUT_NAME`).

## Without PLUMED

For a short run, a test, or a machine with no PLUMED build,
`entrovamp.cv.BiasedCalculator` adds a well-tempered metadynamics bias to any ASE
calculator, driving the same CV through autograd. It is not a replacement for
production runs, but it needs nothing beyond `ase` and `torch`.
