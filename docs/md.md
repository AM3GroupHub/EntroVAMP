# The `md/` folder in detail

This page holds the detail behind `md/README.md` and the four system READMEs: the layout
and who owns each part, the manifest fields, what `python md/manifest.py --check`
verifies, how the analysis reads a run, the map of links, the analysis caches, and, per
system, the records too long for its README (sources, the copies and the lines they
replaced, analysis windows).

## Layout

```
md/<system>/
  README.md                  the system: runs, files, usage, protocol with sources
  code/                      the inputs that generate the MD: decks, starting structures,
                             job and launch scripts; in es/<system>/, code/unbiased/ and
                             code/biased/ (with env_notes.md, what the launchers need)
  results/
    manifest.yaml            committed: what every trajectory file is
    .gitkeep
    <trajectory files>       symlinks, git-ignored
  cache/                     optional, git-ignored, never committed: per-chunk
    <run>/<chunk>.npz        trajectory caches of the analysis (below)
```

A system is a folder with a `results/manifest.yaml`, named by its path under `md/`, one
or two components: `agi`, `li3ps4`, `es/agi`. A run is named `<system>/<run>`
(`agi/alpha_400K`, `es/agi/alpha_380K_npt`): the system is everything
before the last `/`. The manifest's `system:` field, the keys of `md/results_map.yaml`,
and the arguments of `md/manifest.py` and `md/link_results.py` are that path. `md/es/`
itself is not a system: it holds no `results/`.

| part | owner |
| --- | --- |
| `md/<system>/code/` and `README.md` | whoever adds that system's MD inputs |
| `md/<system>/results/manifest.yaml` | the same; it must describe the files exactly |
| `md/manifest.py`, `md/link_results.py`, `md/README.md`, `tests/md/test_md_folder.py` | the EntroVAMP maintainers |
| `md/results_map.yaml` | each machine's user; never committed |

## Manifest fields

A results folder holds trajectory files and a committed `manifest.yaml`. File paths in
the manifest are relative to `results/` and are listed in trajectory order. Top level:
`contract` (1, or 2 when a run has companions), `system` (the folder's path under
`md/`), an optional one-line `description`, and `runs`, one entry per run (a run = one
trajectory, possibly in chunks). Per run (`manifest.py` rejects unknown keys, so a typo is
an error):

| field | required | meaning |
| --- | --- | --- |
| `name` | yes | unique run name, `[A-Za-z0-9_.-]+`, e.g. `alpha_400K` |
| `files` | yes | paths relative to `results/`, in order; several when one run is split into chunks; unique across the manifest |
| `format` | yes | `lammps-dump-text` (the only format so far) |
| `n_atoms` | yes | atoms per frame |
| `type_map` | yes | LAMMPS type (int) -> element symbol, e.g. `{1: Ag, 2: I}` |
| `timestep_fs` | yes | time between **saved** frames, fs |
| `temperature_K` | yes | target temperature, K |
| `ensemble` | yes | text whose first word is `NVE`, `NVT`, `NPT` or `NPH`; thermostat/barostat details may follow |
| `n_frames` | yes | frames over all files (int), one value per file (list), or `null` when not known -- never a guess |
| `has_velocities` | yes | `true` when the dump has `vx vy vz` (needed for S_vib) |
| `potential` | yes | `{name: ..., hash: <string or null>, file: <bare file name, optional>}`; `hash` is `null` unless one was recorded |
| `produced_by` | yes | a role or campaign, never a person's name or initials |
| `phase` | no | phase label |
| `t_eq_ps` | no | equilibration cut, ps: frames with time **strictly greater** than `t_eq_ps` are analysed, time counted from the run's first saved frame (frame k at k x `timestep_fs`) |
| `n_frames_used` | no | frames the existing result used; with an integer `n_frames` and `t_eq_ps`, the validator requires `n_frames_used = n_frames - (floor(1000 t_eq_ps / timestep_fs) + 1)` |
| `integration_timestep_fs` | no | MD integration step, fs; when given, `--check` verifies the frame spacing |
| `pressure_bar` | no | barostat target, bar |
| `notes` | no | free text |
| `companions` | no, contract 2 only | the files a run carries beside its trajectory, by key, each a path relative to `results/`, linked like the trajectory files |

**Contract 2: the companion files of a run.** Contract 2 is contract 1 plus `companions`;
every contract-1 manifest stays valid. A biased (metadynamics) run needs more than its
dump to be read again, and any run may carry its log or the configuration it wrote:

| key | item | `--check` reads |
| --- | --- | --- |
| `colvar` | PLUMED `PRINT` output: time and the CVs, bias | first line starts `#! FIELDS time`; the times of the first two data rows differ by a whole number (>= 1) of `integration_timestep_fs` / 1000 ps (to 1e-6 ps, PLUMED's `%f`) |
| `hills` | PLUMED `METAD` hills file | first line starts `#! FIELDS time` |
| `deck` | the PLUMED input | exists |
| `cv_models` | the CV model files the deck loads -- a **list**, even of one | each exists |
| `log` | the engine's log | exists |
| `start_data` | the configuration the run (or runs started from it) began with, a LAMMPS data file (`write_data`) | holds a `<N> atoms` header line (a count other than `n_atoms` is a warning) |

Only these six keys are accepted; a run may give any subset of them. Companion paths
are unique across the whole manifest together with `files`. A `start_data` belongs to the
run that wrote it, and the biased runs launched from it name that run (`<system>/<run>`,
key `start_data`) instead of repeating the file. A colvar of a run without
`integration_timestep_fs`, or with fewer than two data rows, is a warning (its spacing is
not checked). Switch a manifest to contract 2 only when a run gets companions.

The top level and a run with companion files:

```yaml
contract: 2          # version of this contract: 1, or 2 when a run has companions
system: es/agi       # the folder's path under md/: agi, li3ps4, es/agi
description: ...     # optional, one line
runs:
  - name: biased_s1                 # an illustration, not a run of this repository
    files: [es/biased_s1/traj.lammpstrj]
    # ... the contract-1 fields ...
    companions:
      colvar: es/biased_s1/COLVAR
      hills: es/biased_s1/HILLS
      deck: es/biased_s1/plumed.dat
      cv_models: [es/biased_s1/cv_1.pt, es/biased_s1/cv_2.pt]
      log: es/biased_s1/lmp.log
```

Any run may carry companions: the unbiased AgI alpha run at 380 K carries its last
configuration as `start_data`. No path may be
both a file and a companion, or a companion of two runs.

From Python (no `entrovamp` import, pyyaml only):

```python
import importlib.util
spec = importlib.util.spec_from_file_location("md_manifest", "md/manifest.py")
manifest = importlib.util.module_from_spec(spec); spec.loader.exec_module(manifest)
manifest.run_files("li3ps4", "alpha_300K")   # absolute paths of the 4 chunks, in order
manifest.companion_files("<system>", "<run>", "colvar")   # [absolute path]
```

## Checks

`python md/manifest.py --check` verifies every entry against the linked files: each file
exists, and its header and first two frames agree with the manifest (atom count;
`id`, `type`, position and -- iff `has_velocities` -- velocity columns; every atom type
in `type_map`; the step spacing times `integration_timestep_fs` equals `timestep_fs`;
the chunks of a run start at increasing timesteps). It also seeks to each file's tail
for its last TIMESTEP and checks every chunk seam: the next chunk must start one frame
spacing after the previous one ends (a repeated seam frame is a warning, a gap or an
overlap a failure), and the frame count implied by the first and last timesteps must
equal `n_frames`. A file with a single frame is reported as a warning (its spacing
cannot be checked). It reads only those frames and tails; the files are 5 to 30 GB
each. `--seams` prints every seam. Each companion is checked as the companion table
above says, from its first lines.

`run_files` and `companion_files` raise `MissingLinkError` naming the file and telling
you to run `python md/link_results.py` if a link is missing or dangling;
`companion_files` raises `KeyError` for a key outside the six or one the run lacks.

## Runs in the analysis

An `entrovamp svib` config names a run instead of repeating its facts:

```yaml
md_run: li3ps4/gamma_300K        # <system>/<run> of md/<system>/results/manifest.yaml
segment_frames: 2048             # analysis settings stay in the config
kind: classical
# ...
```

From the manifest the driver takes the run's `files` (in order), `timestep_fs` as
`dt_fs`, `type_map`, `temperature_K` as `T_K`, and, when the run has `t_eq_ps` and the
config states neither `skip_frames` nor `start_frac`, the cut `skip_frames =
floor(1000 t_eq_ps / timestep_fs) + 1` (the frames with time strictly greater than
`t_eq_ps`). A `dt_fs`, `T_K` or `type_map` the config also states must agree with the
manifest, or the run is refused naming both values; `md_run` together with
`traj_file` is refused. The files are checked against the manifest too: its `n_atoms`
against the dump's atom count, and, when the cut came from `t_eq_ps`, its
`n_frames_used` against the frames used; a mismatch is an error naming both numbers.
The report records `md_run`, `md_files` (relative to `md/`) and `md_settings` (which
setting came from the manifest). `md/` is `$ENTROVAMP_MD` if set, else the nearest
ancestor of the config file that holds an `md/` with at least one
`*/results/manifest.yaml` (an `md/` without one is passed over). The package reads
the manifest with its own small reader (`entrovamp.data.read_md_run`, which never
imports `manifest.py`; `tests/unit/test_svib_md_run.py` checks that the two agree on every
run). A run whose files are not linked is refused with "run `python
md/link_results.py`". From Python: `entrovamp.svib.svib_from_trajectory(md_run=...)`.
A run's companions come the same way: `read_md_run("<system>/<run>").companions`
(`{key: (path, ...)}`, relative to `results/`) and `.companion("start_data")` (the
absolute paths, with the same "run `python md/link_results.py`" error for a missing
or dangling link, and `MdRunError` for an unknown key or one the run lacks).

## The map of links

The links are machine-local: a symlink's target is an absolute path that is valid on
one machine only, so the links and the map are git-ignored and only the manifest is
committed. Every path of the manifest is linked, the companions as well as the files.
When one system's files live in several trees, the map gives a root per manifest path
prefix beside (or instead of) `root`:

```yaml
<system>:
  root: /path/to/unbiased         # run.dump -> /path/to/unbiased/run.dump
  prefixes:                       # es/<rest> -> /path/to/biased_runs/<rest>
    es/: /path/to/biased_runs
  files:                          # one file somewhere else
    es/biased_s1/COLVAR: /path/to/elsewhere/COLVAR
```

A `files:` entry wins over everything; otherwise the longest prefix the path starts
with, in whole components (`es/` reaches `es/x`, not `esx/`), wins over `root`, which
may be left out when the prefixes reach every path. A `files:` entry or a prefix that
names no path of the manifest is refused (a typo would otherwise pass silently); a path
that neither a prefix nor a root reaches is reported as a missing source.

`link_results.py` is safe to rerun: correct links are left alone, a link pointing
elsewhere is re-pointed, a regular file in the way is refused (never overwritten), a
missing source is reported without creating a dangling link, and nothing is written
outside `md/<system>/results/`. `--dry-run` prints what it would do. Each link points at
the RESOLVED real file, not at any symlink the map's root goes through. When a source
tree moves or is re-pointed, edit the map if needed and rerun
`python md/link_results.py` (then `--check`).

## The analysis caches

`cache/` belongs to the analysis, not to the MD: `md/li3ps4/cache/<run>/` is where
the trajectory caches of the Li3PS4 analysis go. One `.npz` per chunk file of
the manifest run, named after it (`<run>_c1_traj.dump` -> `<run>_c1_traj.npz`). A
parsed cache is a real multi-GB file, so `cache/` is the one place under `md/` where
the 1 MB limit does not apply; it is still never committed. The package's trajectory
loader (`entrovamp train`) writes its own `.cache_*.npz` beside the trajectory it
parses, except in an `md/<system>/results/` folder, where it writes none (it still
reads one that is there) and logs that the config key `data.cache_dir` puts the cache
elsewhere.

## Adding a run or a system

1. Put the generation code in `md/<system>/code/` and describe it in the system's
   `README.md` (the same headings as the other systems).
2. Add the run to `md/<system>/results/manifest.yaml`.
3. A new system also needs `results/.gitkeep`, a root in `results_map.example.yaml`,
   and its name in `SYSTEMS` of `tests/md/test_md_folder.py`. Its folder is
   `md/<name>/`, or `md/es/<name>/` for an enhanced-sampling system (named `es/<name>`);
   no deeper.
4. Point `md/results_map.yaml` at the files, run `python md/link_results.py`, then
   `python md/manifest.py --check` and `pytest tests/md/test_md_folder.py`. `--check`
   must pass before committing.

Never commit a trajectory, a model file, a restart file, a symlink, or any file over
1 MB under `md/`; `tests/md/test_md_folder.py` fails if one appears (on disk, outside
the git-ignored `cache/`; in git, anywhere).

## Inputs and trajectories

The original trajectories are not released; the inputs that regenerate them are, as
statistically equivalent runs, not the same bytes (the engine is not bitwise
reproducible). The four `code/` folders hold the decks and
starting structures of every MD run of the paper, and the launch scripts of the AgI 400 K
and enhanced-sampling runs; the Li3PS4 driver and job scripts are not in this repository
(`md/li3ps4/README.md`, Protocol). Not released: the latent AgI campaign's original launcher and
in-model file (its LAMMPS input is transcribed in
`experiments/es_agi/run/md/es_agi_latent.in`, the in-model file is rebuilt by
`experiments/es_agi/run/08_mliap_latent.sh`), and the enhanced-sampling campaign
records. The starting configuration of the AgI biased runs (`final2.data`; the unbiased
alpha run's last configuration) and the enhanced-sampling models are in the released
set under `data/released/` (`data/README.md`), not under `md/`. The Li3PS4 runs regenerate
only with their fine-tuned potential, which is not distributed.

## AgI 400 K (`md/agi`)

### Sources

- [D] the six decks `md/agi/code/<phase>/<STAGE>/in.lammps` and the structure files beside
  them;
- [R] the AgI campaign's record of these inputs, which read the six run logs and the
  archived engine and model files; the record is not kept in this repository, and its
  facts are copied here and in `md/agi/README.md`;
- [SI] `Supplemental_Material.tex`, section "MD simulations", its AgI paragraph and Table
  `tab:md`;
- [H] the production dump headers (first two and last frame, read 2026-11-14).

### Starting structures

The NPT start files hold the starting structures, including the Ag site occupations.
Box lengths before the NPT equilibration [the files]:

| phase | Ag + I | box (Å) | structure |
| --- | --- | --- | --- |
| alpha | 256 + 256 | 28.284271 x 28.284271 x 20.000000 | bcc I, $a = 5.0$ Å, 4 x 4 x 4 rotated cells $(\sqrt2 a, \sqrt2 a, a)$ |
| gamma (cubic) | 256 + 256 | 26.427115 x 26.427115 x 26.427115 | zinc blende, 4 x 4 x 4 conventional cells, $a_c = 6.606779$ Å |
| beta (hexagonal, `hcp`) | 216 + 216 | 28.003910 x 24.252096 x 22.959190 | wurtzite, 6 x 3 x 3 eight-atom cells $(a_h, \sqrt3 a_h, c_h)$, $a_h = 4.667318$ Å, $c_h = 7.653063$ Å |

ASE wrote the alpha file (positions only); LAMMPS draws its velocities at 400 K with seed
8257 [D]. The cubic and hexagonal files are OVITO 3.10.6 exports with displaced positions
and velocities, in boxes that are exactly the ideal ones; the hexagonal box carries an
`xy` tilt of $-1.4\times10^{-14}$ Å [the files]. `code/.gitattributes` keeps their CRLF
line endings; `code/SHA256SUMS` holds the sha256 of all six structure files
(`sha256sum -c SHA256SUMS` in `md/agi/code/`). The NVT start files are written by
`select_equilibrium_frame.py`; their first line reads `units = unknown`, and the selector
rerun on the archived logs writes `units = metal` there, the rest numerically identical
[R]. Not recorded: how
the alpha Ag sites were chosen, how the cubic and hexagonal files were made, and whether
the NPT heating of beta and gamma from 1 to 400 K over 400 ps, which a draft note
describes, was run; the SI does not state it.

### The NVT start frame

`select_equilibrium_frame.py` matches dump and thermo records by step, discards the first
5000 matched frames (50 ps), averages the instantaneous density (total mass over the
frame's volume) over the 15001 frames from 50.00 to 200.00 ps, and takes the frame whose
density is closest to that mean; ties go to the smallest $|T - 400|$, then the latest
step. It writes the cell, ids, types, wrapped positions, image flags and velocities.
Selected frames [R; the start files' first line and boxes]:

| phase | mean density 50-200 ps (g/cm$^3$) | step | $T$ (K) | volume (Å$^3$) |
| --- | --- | --- | --- | --- |
| alpha | 5.561075 | 72930 | 380.07 | 17946.367 |
| gamma (cubic) | 5.439441 | 195750 | 436.97 | 18347.677 |
| beta (hexagonal) | 5.420981 | 147290 | 421.64 | 15533.547 |

[R] states that the rule recovers the three start files from the archived NPT logs and
dumps, numerically identical. Checked here on 2026-11-30 without those logs: each start
file's step lies in the 50-200 ps interval, and frame 0 of each production dump, given
the selector with a one-row log at that step, comes back as the start file (ids, types,
image flags and velocities equal, positions to $1.1\times10^{-14}$ Å). Whether the
5000-frame skip was the setting of the original selection is not recorded.

### The engine and the potential

[R]: LAMMPS 10 Sep 2025, the ACEsuit fork at commit
`4d222cb3ee2a6b14083c778968497bf9e0efc4b4`, Kokkos 4.6.2, LibTorch 2.2.0+cu121, CUDA
12.1.1, C++17, Kokkos target Hopper SM90; all six logs record double precision, one MPI
rank, one OpenMP thread, one GPU (its model is not recorded). The potential is MACE-MH-1
with the `matpes_r2scan` head (head index 0 of the TorchScript file), 6 Å cutoff,
float64, `pair_style mace no_domain_decomposition`; the archived TorchScript file has
sha256 `0b4b235f8a78d17631fc9067ed086e945ce954285b6d5a23666b75d2f10774d9`. The
foundation checkpoint `mace-mh-1.model` (release `mace_mh_1` of the mace-foundations
repository) has sha256
`a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47` and is distributed
under the Academic Software License (`docs/env_es.md`; model card
https://huggingface.co/mace-foundations/mace-mh-1, paper arXiv:2510.25380). Not recorded:
whether the archived file was exported from that checkpoint, and with which mace-torch version (the
archived Python environment was Python 3.9).

The export, with mace-torch 0.3.14 or later (a fresh export can differ in its bytes):

```bash
curl -fL -o mace-mh-1.model \
  https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model
printf '%s  %s\n' a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47 mace-mh-1.model | sha256sum -c -
python -m mace.cli.create_lammps_model mace-mh-1.model \
  --head matpes_r2scan --dtype float64 --format libtorch
mv mace-mh-1.model-lammps.pt mace-mh-1-matpes_r2scan.model-lammps.pt
```

The engine, with an MPI, a CUDA toolkit and the CUDA 12.1 LibTorch 2.2.0 distribution at
`LIBTORCH_ROOT` (for another GPU, set its Kokkos architecture option instead of
Hopper90):

```bash
git clone --branch mace https://github.com/ACEsuit/lammps.git lammps-mace
git -C lammps-mace checkout 4d222cb3ee2a6b14083c778968497bf9e0efc4b4
cmake -S lammps-mace/cmake -B lammps-mace/build \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
  -DCMAKE_CXX_COMPILER="$PWD/lammps-mace/lib/kokkos/bin/nvcc_wrapper" \
  -DCMAKE_PREFIX_PATH="${LIBTORCH_ROOT:?set LIBTORCH_ROOT to the LibTorch directory}" \
  -DBUILD_MPI=ON -DBUILD_SHARED_LIBS=ON -DPKG_ML-MACE=ON \
  -DPKG_KOKKOS=ON -DKokkos_ENABLE_CUDA=ON -DKokkos_ARCH_HOPPER90=ON
cmake --build lammps-mace/build --parallel 4
```

### Analysis window

`experiments/entropy_agi/system.yaml` quotes on the last 70% (`start_frac: 0.3`, from
600 ps, 1.4 ns). The SI gives the same window as 0.6-2.0 ns: Table `tab:windows`, the
caption of `fig:Ag_msd` and its "AgI entropies" subsection. The manifest leaves `t_eq_ps`
out; the window lives in the experiment's config. Two records say otherwise:
a draft note says the final 1.5 ns, and the spectra
of [R] cover the last 1.5 ns (150000 frames). Whether the paper's $S_\mathrm{vib}$ came
from those spectra or from the 0.6-2.0 ns window is not recorded; this repository's
analysis uses 0.6-2.0 ns.

### The dump files

The decks write `SUPERCELL.dump`; the manifest names the files
`{alpha,hcp,cubic}-AgI-NVT-400K.dump` (16.6 GB together; the files behind
`$ENTROVAMP_DATA/Data/AgI/`). Who renamed them, and whether anything else changed: not
recorded. From the files [H]: atom ids are not sorted within a frame; alpha
and cubic have orthogonal boxes, hcp a triclinic header (`ITEM: BOX BOUNDS xy xz yz pp pp
pp`); both types are 1:1 in every phase, so the header alone cannot tell which type is Ag
(the decks' `pair_coeff * * potential.pt Ag I` do; `tests/test_tiny_data.py` also pins it
by Ag's mobility).

### Files, usage and protocol in full

The long form of `md/agi/README.md`: every file, the usage notes and the protocol with all its
qualifications and gaps.

**Files.**

| file | contents |
| --- | --- |
| `code/<phase>/NPT/in.lammps` | 200 ps NPT at 400 K and 1 bar from the phase's start structure |
| `code/alpha/NPT/SUPERCELL.lmp` | alpha start: 256 Ag + 256 I, positions only (ASE) |
| `code/cubic/NPT/SUPERCELL-cubic.lmp`, `code/hcp/NPT/SUPERCELL-hcp.lmp` | gamma, beta starts: positions and velocities (OVITO 3.10.6, CRLF) |
| `code/<phase>/NVT/in.lammps` | 2 ns NVT at 400 K from the selected NPT frame |
| `code/<phase>/NVT/AgI-<phase>.data` | the selected NPT frame: cell, positions, image flags, velocities |
| `code/run_stage.sh`, `code/run_stage.pbs` | run one stage of one phase in a new folder; its PBS wrapper |
| `code/select_equilibrium_frame.py` | picks the NVT start frame from an NPT dump and its log |
| `code/SHA256SUMS`, `code/.gitattributes` | checksums of the six structure files; keep their bytes |
| `results/manifest.yaml` | the three runs, 200001 frames each (hand-written) |

**Usage.**

From `md/agi/code`, with `LAMMPS_BIN` a LAMMPS with `pair_style mace`, `MODEL` the MACE-MH-1
TorchScript export (`docs/md.md`, "The engine and the potential"), `RUNS` a new folder:

```sh
bash run_stage.sh alpha NPT $RUNS/alpha/NPT $MODEL
python select_equilibrium_frame.py $RUNS/alpha/NPT/SUPERCELL.dump \
    $RUNS/alpha/NPT/log.lammps --skip-frames 5000 --out $RUNS/alpha/selected.data
bash run_stage.sh alpha NVT $RUNS/alpha/NVT $MODEL $RUNS/alpha/selected.data
```

A stage links the model as `potential.pt` and writes `log.lammps`, `SUPERCELL.dump` and
`final.data` in its run folder. Without the fifth argument, NVT starts from the committed
`AgI-<phase>.data`. PBS: `qsub -v PHASE,STAGE,RUNS,MODEL,LAMMPS_BIN[,SELECTED_DATA] run_stage.pbs`.

**Protocol.**

[R] the campaign's record of these inputs, [H] the dump headers (`docs/md.md`).

- Engine: LAMMPS 10 Sep 2025, ACEsuit fork `4d222cb`, Kokkos, one GPU, double precision. [R]
- Potential: MACE-MH-1 `matpes_r2scan` [SI]; float64 TorchScript, sha256 `0b4b235f…10774d9` [R; not re-measured].
- Time step 1 fs; type 1 = Ag, 2 = I; metal units; skin 2.0 Å, every 10 steps. [decks; SI]
- NPT: 200 ps, `npt temp 400 400 0.1 iso 1 1 1.0`; chain 3, MTK (LAMMPS defaults). [decks; SI]
- Velocities: alpha Gaussian at 400 K, seed 8257; beta, gamma from their start files. [decks]
- NVT start: density closest to the 50-200 ps mean of the NPT run. [selector; SI]
- NVT: 2 ns, `nvt temp 400 400 0.1`, from the selected frame's cell and velocities. [decks; SI]
- Dump every 10 steps (10 fs): `id type xu yu zu vx vy vz`; thermo every 10 steps. [decks; H]
- Not recorded: the alpha Ag placement; how the beta, gamma starts were made and whether they were first
  heated; whether these decks and `run_stage.sh` ran unedited; who renamed `SUPERCELL.dump`; the model's mace-torch version.

## Li3PS4 (`md/li3ps4`)

### Sources

- [D] the decks `md/li3ps4/code/in.iso_exp`, `in.iso_extra`, `in.ext`: byte copies of
  those the runs read, from the campaign's data package (their md5 equals the campaign's
  staged list; no line holds a machine path, so none is replaced);
- [M] the data package's software record `MD_SOFTWARE.txt` and the engine's CMake cache;
- [R] the campaign's `README.md` (its "57 chains" predates the 725/775 K and 850-1000 K
  runs; the run tree has 75); [U] its piece lists (`units.txt`); [L] the chunk logs;
- [S] the reference S_vib analysis and its notes;
- [H] the dump headers, first two frames of every file, read 2026-11-14;
- [SI] `Supplemental_Material.tex`, section `si:lps_md` and Table `tab:md`.

### The decks

`in.iso_exp` runs the first piece of a main-grid run: a step-0 single point (`run 0`, then
the `SINGLEPOINT` and `STRESS0` lines), the minimisation, 200 ps of NPT,
`reset_timestep 0`, then `nprod` production steps; it writes rolling restarts every 50000
steps (`<tag>.c1.restart.A`, `.B`) and `<tag>_c1_end.restart`. `in.iso_extra` is
`in.iso_exp` with the velocity seed as the variable `vseed` (the dense grid and the
alpha repeats). `in.ext` reads the previous piece's end restart, evaluates it once
(`run 0`, `RESUME` line) and runs `run <endstep> upto` with no `reset_timestep`, so the
step numbering continues. The campaign's piece script `run_piece.sh` killed a first piece
whose step-0 energy missed the reference of `ase_reference.json` by more than $10^{-4}$
eV; that script, the job scripts and `ase_reference.json` are not in this repository.
The decks' comments name campaign paths that are not here: `simulation/iso_campaign/in.iso1`,
`../in.cont` and `../iso_expcell_300-800K_5ns/in.iso_exp`.

### The engine and the potential

[M]: LAMMPS source commit `a77385e727df9ef6bedd452df5e51ae043d8aec9` (2026-08-31; the chunk
logs' first line reads "LAMMPS (4 Jul 2026 - Development)" [L]), a Release build with
`Kokkos_ENABLE_CUDA`, `Kokkos_ARCH_AMPERE80`, `Kokkos_ENABLE_SERIAL`, `PKG_KOKKOS`,
`PKG_ML-IAP` with `MLIAP_ENABLE_PYTHON`, `PKG_ML-SNAP`, `PKG_MISC` and `PKG_PYTHON`; the
Python environment of the runs: Python 3.11.16, torch 2.13.0+cu126, mace 0.3.16, numpy
2.4.6. The runs load `pair_style mliap unified <file> 0`, one GPU per run. The potential is
`R2_S10_150`, MACE-MH-1 fine-tuned to r2SCAN+rVV10 (SI `si:lps_mlip`), exported with
`mace_create_lammps_model R2_S10_150.model --format mliap` (float64, the default) to
`R2_S10_150.model-mliap_lammps.pt`; that file's sha256 is
`90fccd696139b2eda1f128a886a2a83d18b0ce2326d1feb7e6102547b4a09322`, measured on
2026-11-30, and its md5 `1fd832d8bf9ff4e7a79db49ada421daf` is the one [M] gives. The
potential is not in this repository, and no committed script needs it.

### Runs outside the main grid

`code/runs.csv` lists 123 runs: 75 main grid (seed 42), 12 dense grid at 312.5, 337.5,
362.5 and 387.5 K (seed 42) and 36 alpha repeats at 300-400 K every 12.5 K (seeds 43-46).
The manifest covers the 75 main-grid runs. The piece layout of the other 48 is not in
`runs.csv`. The data package's piece lists give a first piece to step 1600000 and later
pieces to 3300200 and 5000000, and, for seeds 44-46 at 300 and 350 K, pieces c1 to c5
(ending at 1600000, 2450000, 3300200, 4150000, 5000000) with a resumed piece c2b at 350 K
after c2 stopped; the overlap rule of c2 and c2b is not recorded. Some repeat pieces ran
on a second cluster; whether its build was the same is not recorded.

### Analysis cut (`t_eq_ps`, `n_frames_used`)

Frames with time strictly greater than `t_eq_ps` are analysed, time counted from the
first saved frame of c1 (step 0, 1 fs per step). This is what the reference
`svib_iso.py` does [S]: it skips every velocity frame with `step <= t_eq * 1e3`.
`t_eq_ps` and `n_frames_used` (the number of frames the reference S_vib used) are copied
from `iso_summary.csv` [S]; the manifest validator checks that
`n_frames_used = n_frames - (floor(1000 t_eq_ps / 6) + 1)` for every run.

How t_eq was chosen [S]: a start in 0, 50, ..., 500 ps is stationary when neither
potential energy nor volume per atom drifts above 3 standard errors after it; t_eq is
the first start from which every later one is also stationary, or 500 ps when there is
none (`eq_found` False). The `window_ps` column and the S_vib README's "Analysis window"
table start 0.2 ps later (0.2, 500.2, 1500.2 ...): that is the first thermo sample after
the cut (thermo every 200 steps), not a frame cut; `window start = t_eq + 0.2` holds for
all 75 runs.

| t_eq_ps | n_frames_used | runs |
| --- | --- | --- |
| 0 | 833333 | the other 62 |
| 100 | 816667 | gamma 950 K |
| 350 | 775000 | gamma 1000 K |
| 500 (no stationary start) | 750000 | alpha 350, 375, 400, 475 K; beta 400, 500, 950, 1000 K; gamma 850, 900 K |
| 1500 | 583333 | alpha 300 K |

The campaign README [R] gives a different, S_config report window ("from 600 ps, alpha
300 K from 1.5 ns"); it is not recorded per run in the manifest.

### alpha 300 K: two frame sets

The potential energy of this run steps down at about 1.15 ns, so its S_vib uses the frames
after 1500 ps (583333 frames, c2..c4) and its S_config models were trained and encoded on
the 583334 frames from step 1500000 inclusive. `md/` keeps c1..c4 in order and records
`t_eq_ps: 1500.0`, `n_frames_used: 583333`.

### Manifest check

`results/manifest.yaml`: 75 runs, 300 files, 1.76 TB of link targets.
`python md/manifest.py --check li3ps4` reads each file's last
timestep from its tail: all 225 chunk seams are consecutive (last step + 6 = next first
step) and the timesteps give 833334 frames per run.

## AgI 380 K enhanced sampling (`md/es/agi`)

### Code

The research code and run folders behind these runs are not released. "Copy": in this
repository, byte for byte but for the lines that held a machine path (below;
`tests/md/test_md_code_es.py` pins the copies). "Transcribed": edited, the edits listed in
`md/es/agi/code/biased/env_notes.md`.

| item | location |
| --- | --- |
| 380 K training runs, first job | copy: `unbiased/mh1_agi_ctrl390.in` (`-var TK 380`) and `unbiased/pbs_mh1_agi_ctrl390.pbs` (seed rule) |
| their starting cells | copy: `unbiased/cells/agi_st2_{alpha512,cubic512,hcp432}_built.data`, and the builder that writes them byte for byte, `unbiased/cells/build_agi_stage2_cells.py`, with the module it imports, `build_agi_alpha12.py` (both: the code as run, comments shortened) |
| 380 K training runs, continuation | copy: `unbiased/mh1_agi_ctrl390_cont.in` and `unbiased/pbs_mh1_agi_ctrl390_cont.pbs`, the revision the runs read |
| the one-file trajectory of each 380 K run | copy: `unbiased/concat_lammps_dumps.py` (writes `traj_full.lammpstrj`) |
| GNN-CV metadynamics, LAMMPS deck | transcribed: `biased/es_agi.in` (`-var TK 380 -var startfile <final2.data> -var seed N -var plumedfile <deck>`) |
| its launcher | transcribed: `biased/es_agi_bundle.pbs` |
| GNN-CV PLUMED decks | written by `experiments/es_agi/run/04_deck.sh` from `experiments/es_agi/configs/deck_{halpha,path_hcp,path_cubic}.yaml` |
| latent-CV metadynamics, LAMMPS deck | transcribed: `experiments/es_agi/run/md/es_agi_latent.in`, launched by `experiments/es_agi/run/09_md_latent.sh` |
| latent-CV PLUMED-format decks | recorded in `experiments/es_agi/configs/deck_*_latent.yaml` |
| the latent campaign's in-model ML-IAP file `mles_ml380mlp64.pt` | ported in `src/entrovamp/models/feature_mliap*.py`, rebuilt by `experiments/es_agi/run/08_mliap_latent.sh` |

The deck and the CV files each biased run actually used are linked as companions of that
run (never committed).

### The copies

Each file of `md/es/agi/code/unbiased/` is a copy of the campaign's file, byte
for byte except the lines that held a path of the original machine or the scheduler's
project id, and comment lines that named a folder of the research code (the two cell
builders: the code as run, comments shortened): they now read `MH1_POTENTIAL_MATPES_R2SCAN`, `ENV_SETUP`, `REPO` and `CELLS`, or
hold a placeholder (`#PBS -P <your-project-id>`). No hash of an original is given. The job
scripts keep the original queue line `#PBS -q ai` and resources: replace them with your
site's. `tests/md/test_md_code_es.py` pins every copy by sha256.

### The three unbiased runs

| manifest run | starting cell | velocity seed | first job: whole frames, torn frame | continuation | `traj_full`: job 1, then job 2 |
| --- | --- | --- | --- | --- | --- |
| `alpha_380K_npt` | `agi_st2_alpha512_built.data` | 79001 | steps 0 to 514680; torn at 514690 | steps 500000 to 1100000 | 0 to 514680, then 514690 to 1100000 |
| `cubic_380K_npt` | `agi_st2_cubic512_built.data` | 79101 | steps 0 to 512630; torn at 512640 | steps 500000 to 1100000 | 0 to 512630, then 512640 to 1100000 |
| `hcp_380K_npt` | `agi_st2_hcp432_built.data` | 79201 | steps 0 to 515870; torn at 515880 | steps 500000 to 1100000 | 0 to 515870, then 515880 to 1100000 |

Each run is two jobs: the first (`pbs_mh1_agi_ctrl390.pbs`, `TK=380`, 1 ns asked) was
stopped by an outage, and the continuation (`pbs_mh1_agi_ctrl390_cont.pbs`,
`NSTEPS=600000`) ran from its restart at step 500000 to step 1100000 and wrote
`final2.data`, the start of every biased run. `concat_lammps_dumps.py` joins the two dumps
into `traj_full.lammpstrj`: job 1 to its last whole frame, job 2 from the next step. The two
jobs had diverged by then, so the 250-1100 ps training window holds one seam per run (at
most 30 of its lagged pairs straddle it).

### Protocol of the unbiased runs

| item | value | source |
| --- | --- | --- |
| engine | LAMMPS 10 Dec 2025 (Development), Kokkos 5.0.0, double precision, one GPU, one process | the head of every `run.out` and `run2.out` of the run folders |
| potential | MACE-MH-1, `matpes_r2scan` head, ML-IAP cuEquivariance fp32 export `mace-mh-1_matpes_r2scan-mliap_cueq_fp32.pt`, sha256 `cc0d7f58eaa27f8061cf6ed9670b42e651f10aee2481a9bd13c06e2726a7ff5d`; `pair_style mliap unified ${model} no`, `pair_coeff * * Ag I` (type 1 Ag, type 2 I) | decks lines 40-42 (cont 18-20); the `pair_style` line of every `lmp.log`; every lmp.log of the 95 runs names the file; `model_sha256` in the latent runs' `provenance.txt` equals the file's sha256; the file is dated 2026-08-23, before every run |
| potential source | not shipped. The public foundation model `mace-mh-1.model` (release `mace_mh_1` of the mace-foundations repository; URL, checksum, licence in `docs/env_es.md`), exported by the last section of `env/build_lammps.sh` with `MH1_HEAD=matpes_r2scan` | `docs/env_es.md` |
| starting cells | ideal, 0 K, no relaxation: alpha 256 Ag + 256 I, bcc I frame (a = 5.07 A, `<110>/<110>/[001]` orthorhombic setting, 4 x 4 x 4 repeats, box 28.680251 x 28.680251 x 20.28 A) with Ag on random tetrahedral interstitials (seed 20260814, minimum separation 2.0 A); cubic (gamma) zincblende a = 6.499 A, 4 x 4 x 4 conventional cells; hcp (beta) wurtzite a = 4.599 A, c = 7.524 A, u = 3/8, 6 x 6 x 3 cells, Ag ordered on one tetrahedral sublattice, triclinic box (xy = -13.797 A) | the first line of each cell; `cells/build_agi_stage2_cells.py`; the deck's comment lines 17-18 |
| velocities | `velocity all create 380 <seed> mom yes rot yes dist gaussian` | deck line 51; seeds above |
| ensemble | NPT, `fix ens all npt temp 380 380 0.1 tri 1.0 1.0 1.0`: Nose-Hoover thermostat, damping 0.1 ps; barostat on all six cell components (`tri`), 1 bar, damping 1.0 ps | deck line 52 with `-var TK 380`; cont line 29; every continuation `lmp.log` |
| thermostat chain, MTK | not set in the decks, so LAMMPS's `fix nh` defaults: chains of 3 (`tchain`, `pchain`), `mtk yes` | LAMMPS documentation of `fix nh`; `src/fix_nh.cpp` (`mtchain = mpchain = 3`, `mtk_flag = 1`) |
| equilibration | none in the deck: the dump starts at step 0; the training set drops the first 250 ps (`t_eq_ps: 249.99`, 85001 frames used) | deck comment lines 20-23; the manifest |
| training cut | `t_eq_ps: 249.99` is the time of the last equilibration frame on the 10 fs grid; the first frame used is at 250.00 ps, as in the paper's 250 ps cut, and `n_frames_used: 85001` are the frames from 250.00 to 1100.00 ps inclusive (the joint CV's npz: `skip_ps` 250, `lengths` [85001, 85001, 85001], run tree `s1_data/agi_joint_mh1_380.npz`). The validator recomputes `n_frames_used` from the same formula, so another spacing or value is refused | campaign record; the npz |
| MD timestep | 1 fs (`timestep 0.001`) | deck line 47; cont line 25 |
| neighbour list | `neighbor 2.0 bin`, rebuilt when needed, checked every step | deck lines 44-45 |
| length | `traj_full`: steps 0 to 1100000, 1.1 ns, 110001 frames: job 1 to its last whole frame (514680 / 512630 / 515870), job 2 from the next step (above) | the `-var` values above; the files' TIMESTEPs; the manifest (110001 frames) |
| dump | every 10 steps (10 fs), `id type x y z vx vy vz`: wrapped positions and velocities, sorted by atom id (`dump_modify sort id`) | deck lines 56-57; cont 33-34 |
| restarts | binary, every 100000 steps, alternating `tmp1.restart` / `tmp2.restart`; `final.restart` and `final.data` at the end of a job (`final2.*` for the continuation) | deck lines 54, 61-62; cont 31, 38-39 |
| thermo | every 1000 steps: `step temp pe vol press lx ly lz xy xz yz` | deck lines 48-49 |
| speed | 600000 steps in 27300 s for alpha (1.90 ns/day on one GPU; which GPU model is not recorded in the logs) | the `Loop time` and `Performance` lines of the alpha `lmp.log` |
| LAMMPS build | `env/build_lammps.sh` and its runtime environment `env_lmp.sh`; the four facts a build must keep: `docs/env_es.md`, "The MD engine" | `docs/env_es.md` |

Run as `md/es/agi/README.md` ("Usage") says, the decks give trajectories of the same
protocol, statistically equivalent to the campaign's and not the same ones: the engine is
not bitwise reproducible. That usage gives the first job `NSTEPS=500000`, so `traj_full` is
one trajectory, without the campaign's seam. It has not been run.

### Rebuilding the starting cells

The cells are committed (`md/es/agi/code/unbiased/cells/`); the builder that wrote them
is too. It needs numpy only, and imports its helper as
`stage1_graphvamp_cv.analysis.build_agi_alpha12`, the research code's layout, so
that package must be on `PYTHONPATH`:

```sh
B=$(mktemp -d)
mkdir -p "$B/stage1_graphvamp_cv/analysis"
touch "$B/stage1_graphvamp_cv/__init__.py" "$B/stage1_graphvamp_cv/analysis/__init__.py"
cp md/es/agi/code/unbiased/cells/build_agi_alpha12.py "$B/stage1_graphvamp_cv/analysis/"
PYTHONPATH="$B" python md/es/agi/code/unbiased/cells/build_agi_stage2_cells.py \
    --seed 20260814 --out-dir <out-dir>
```

It writes `agi_st2_alpha512_built.data`, `agi_st2_hcp432_built.data`,
`agi_st2_cubic512_built.data` (byte for byte the committed cells) and a fourth,
864-atom alpha cell the runs did not use, then stops with a non-zero exit at that
fourth cell's self-test, whose audit module (`agi_stacking_audit`) is not copied.
`tests/md/test_md_code_es.py::test_committed_the_builder_rebuilds_the_committed_cells`
runs exactly this and compares the three files' sha256.

Runs of your own enter `md/` through the `es/unbiased` prefix of the `es/agi` map entry
(your `final2.data` is the alpha run's `start_data`); then `python md/manifest.py --check
es/agi`, whose frame counts and spacing hold for a run made as above. The joint training
set: `python scripts/build_joint_dataset.py --md-run alpha=es/agi/alpha_380K_npt --md-run
cubic=es/agi/cubic_380K_npt --md-run hcp=es/agi/hcp_380K_npt --out <npz>` (the 250 ps cut
comes from the manifest); training: `docs/experiments/es_agi.md`, "Retraining".

### The biased runs

| item | value | source |
| --- | --- | --- |
| latent biased stage | `mles_ml380mlp64.pt` (MACE-MH-1, the latent CV and the bias in one ML-IAP pair style), sha256 `7def9c77e13cb262215a0f843019ae7418d8db24c604253b7de3284e8fa6ac4e` | `biasmodel_sha256` in `provenance.txt` |
| type map | 1 = Ag, 2 = I; atoms 1-256 Ag, 257-512 I | `pair_coeff * * Ag I` in every deck; `SPECIES1=1-256 SPECIES2=257-512` in every PLUMED deck |
| biased decks | GNN `code/biased/es_agi.in` (transcribed), latent `experiments/es_agi/run/md/es_agi_latent.in` (transcribed): start `agi380_alpha_s1/final2.data` (the `start_data` of `alpha_380K_npt`), velocity seed 95000 + N, 10 ps unbiased NPT (not dumped), `reset_timestep 0`, 1 000 000 biased steps, dump every 100 steps | the decks; every lmp.log (`read_data`, `velocity` lines); the latent runs' `provenance.txt` records the start file's `startfile_sha256` (`1dfdddbc...`); the velocity seeds checked against the folders' N, 76 of 76 on 2026-11-16 and the 16 latent `halpha_s17..s32` on 2026-11-30 |
| PLUMED decks | one deck per family in the run folders: GNN sha256 `cd447db4...`, `1eef5f2e...`, `244cdba9...`; latent `9ba0ff92...`, `5f4df705...`, `fb432801...`; METAD PACE 25, HEIGHT 0.0327 eV, BIASFACTOR 100, TEMP 380, PRINT STRIDE 100 | sha256 of all 92 folders' decks |
| CV files (GNN) | one set in all 44 folders (md5 alpha `2eeb313c...`, cubic `e498a555...`, hcp `077b1f58...`); each deck loads two of them (halpha and path_hcp: alpha + hcp; path_cubic: alpha + cubic), and `cv_models` lists those two; the launch script also copied the third, unloaded file into every folder, which is not listed | md5 of the 44 folders; the decks' `MODEL=` lines |

The paper's runs are the 20 GNN and 32 latent runs biasing $h_\alpha$; the manifest also
lists the path-CV runs, which are not in the paper. Every biased dump holds 10001 frames,
steps 0 to 1000000 every 100; the manifest paths keep the `es/` prefix
(`md/es/agi/results/es/gnn/...`).

### The latent campaign's in-model file

The latent campaign's biased stage loads `mles_ml380mlp64.pt` (MACE-MH-1, the latent CV
and the bias in one ML-IAP model), sha256
`7def9c77e13cb262215a0f843019ae7418d8db24c604253b7de3284e8fa6ac4e`; it is not shipped.
`experiments/es_agi/run/08_mliap_latent.sh` rebuilds it from the potential export and the
latent head (the rebuilt file holds this file's tensors bit for bit, its bytes differ),
and `run/09_md_latent.sh` launches with it.
