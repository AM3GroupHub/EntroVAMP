# Data and paths

This page holds where the package and the experiments look for their inputs (the data
root, the `md/` runs, the run folders of trained models), what of the paper's data is in
the repository and what is not, and what a reader can therefore reproduce. The folder
`data/` itself is described in `data/README.md`.

## Data roots

Paths resolve through `entrovamp.paths`: `$ENTROVAMP_DATA`, else the nearest
`data_roots.yaml`, else `data/tiny` in a source checkout (the working directory in an
installed package). Run folders resolve under `$ENTROVAMP_RUNS`, else the repository's
`checkpoints/` in a source checkout (`./checkpoints` in an installed package)
(`entrovamp.paths.runs_root`).

**One root per machine, not one per tree.** Every experiment names its
trajectories *and* its checkpoints relative to that single root, so
`$ENTROVAMP_DATA` points at the directory that holds both:

```
$ENTROVAMP_DATA/
  Data/AgI/hcp-AgI-NVT-400K.dump            <- system.yaml: data_root: Data/AgI
  checkpoints/checkpoints_AgI/<run>_<timestamp>/encode_cache
                                            <- configs/entropy_hcp.yaml: run_dir
```

`$ENTROVAMP_DATA` is the entry point of the older archive-backed tests and experiments;
newer data comes in two other ways:

* **MD trajectories** through `md/<system>/results/manifest.yaml`: a config names a
  run as `md_run: <system>/<run>`, and the manifest gives its files, type map, timestep
  and temperature. `python md/link_results.py` links the trajectories into
  `md/<system>/results/` (`md/README.md`); `$ENTROVAMP_MD` names another `md/` folder.
  The Li3PS4 grid's per-chunk trajectory caches (`.npz`) sit beside them, in the
  git-ignored `md/li3ps4/cache/`. The trajectory loader of `entrovamp train` writes its
  parsed cache beside the trajectory, but none into `md/<system>/results/`; the config
  key `data.cache_dir` puts it in a folder of your choice. The enhanced-sampling runs
  come in only this way: `md/es/agi` holds 95 runs (three unbiased runs at 380 K, the 44 runs of
  the GNN campaign and the 48 of the latent one; the paper's are the 20 and 32 biasing
  $h_\alpha$, the 24 and 16 biasing a path CV are archived and measured but not in the
  paper); a biased run's deck, COLVAR and HILLS (the GNN
  runs also their CV files; the latent runs' CV is inside their model), and any run's
  `log`, are its companion files in the manifest.
* **Models** through run folders in the repository's top-level `checkpoints/<system>/`
  (git-ignored; `checkpoints/README.md`; the detail is "Run folders" below).

Paths inside a config resolve against the data root, not the repository
(`docs/reference.md`, the last section).

## In the repository and outside it

`data/` holds the bundled toy dataset `data/tiny/` and the released enhanced-sampling set
`data/released/` (`data/README.md`); nothing is linked or written there. **The MD
trajectories are not released.** The released set is the trained enhanced-sampling models
(the joint checkpoint and the latent CV's state head), the CV files this repository
exports from them and the AgI start configuration: 7 files of 5.5 MB in the data root's
layout, each with its size and SHA-256 in `data/released/manifest.json`;
`python scripts/fetch_data.py es_agi` checks them. No model of the two entropy experiments
is released: train one with their `configs/train_*.yaml` on a trajectory of your own.
MACE-MH-1, the potential of the enhanced-sampling MD, is never in the repository, nor is
any file holding its weights: `MH1_FETCH=1 bash env/build_lammps.sh` downloads it from its
authors, under their licence, and exports it (`docs/env_es.md`).

`data/tiny` holds 6.8 MB of committed smoke data — 182 frames of a triclinic
AgI hcp run plus the matching slice of its encode cache — so the quick start
and `pytest` work on a bare clone with no GPU, no pretrained model and no download. It is
a smoke input, not a scientific one: `data/tiny/README.md` shows the run
reporting `mm = 0.298` against a gate of `0.01`, so do not quote a number from it.

More on `data/tiny`:

* The paper's AgI runs are 2 ns per phase (`md/agi/`). On the slice every row of the
  `m_scan` table is above the gate. The full trajectory gives `S_config = 0.712`
  J/(K mol AgI) (0.356 per mole of atoms in Table S8, `tab:agi_entropy`); the slice's
  1.182 J/(K mol Ag) is of the same order and higher, as an undersampled conditional
  entropy is. The full run: `experiments/entropy_agi`.
* `entrovamp.paths.resolve` resolves a config's paths against the data root
  (`$ENTROVAMP_DATA`, then the nearest `data_roots.yaml`, then `data/tiny/`); the error
  message names the resolved path.
* The encode cache is that of the checkpoint
  `AgI_persite_hcp_KAg4_I1_lag30_seed42_20260527_220545`; `scripts/make_tiny_data.py` takes
  every path as an argument.
* `traj_lengths` in the sliced cache is `[182]`: left at the original `200001`, the window
  and split logic would mis-split the slice into plausible wrong numbers instead of an
  error.
* The type map follows the authors' research code (1 = Ag, 2 = I).
  A swapped map keeps every shape and `S_pool` and `S_atom` unchanged, so
  `tests/test_tiny_data.py` checks it physically: Ag, the mobile ion, moves 1.32 Å² over
  the slice against 0.38 Å² for I.

## Reproducibility

What a reader can reproduce, at the three levels the experiments use:

* **redraw** every figure and table from the committed arrays (`figures/`): yes, on a bare
  clone;
* **recompute** the paper's numbers from the paper's runs: no, the runs are not released;
* **regenerate** the enhanced-sampling runs: from a clone. The released models and CV
  files are in it (`data/released/`), the inputs of the MD under `md/es/agi/code/`, and
  the potential is fetched from its public source by one command
  (`docs/env_es.md`); a model retrained on runs of your own serves too. The runs are
  statistically equivalent, not the same bytes: the engine is not bitwise reproducible
  (`docs/contract.md`). The inputs of the entropy table's MD are in it too, under
  `md/agi/code/` (AgI 400 K) and `md/li3ps4/code/` (Li3PS4; its fine-tuned potential is
  not; `docs/md.md`, "Inputs and trajectories"). What each experiment's steps do from a
  bare clone is in its README and its reference page, `docs/experiments/<exp>.md`.

A model retrained from scratch with this repository is checked once, for AgI: one
training per phase at seed 42 with the shipped `configs/train_<phase>.yaml`, on the full
2 ns trajectory, gives the published `S_config` within 7 % in all three phases (one
draw at one seed, not a rate; the detail is the experiment's README).

## Run folders

The layout of a run folder, and the commands that link or train one, are in
`checkpoints/README.md`; this section holds the rest.

**Linking.** `scripts/link_run.py` names the folder after the source directory (`--name`
to choose). Rerunning it is a no-op. A source without `models/` is read flat (an
archived Lightning run keeps its `best-*.ckpt` at the top level), and `--model-glob`
names model files other than `*.ckpt` (`--model-glob head.pt` for a feature head); the
run folder's layout is the same. The linker makes `models/`, `training_config.yaml` and
`train.log` symlinks into the source run directory and real `encode_cache/` (per-file
links with `--encode-cache`), `diagnose/` and `entropy/` folders beside them. Nothing is
ever written into a source.

**The enhanced-sampling models**, `checkpoints/agi_es/`, are
linked by the experiment's own `run/01_fetch.sh`:

| folder | model | linked from |
|---|---|---|
| `agi_es/agi_joint_kag14_mh1_380/` | `best-epoch007-loss-6.8509.ckpt`, the joint AgI model the GNN campaign's CVs come from | `data/released/checkpoints/enhanced_sampling/training/` (`experiments/es_agi/run/01_fetch.sh`) |
| `agi_es/kag14_380_mlp64_s42/` | `head.pt`, the latent campaign's feature head | `data/released/checkpoints/enhanced_sampling/heads/` (the same step) |

`experiments/es_agi/configs/export_latent.yaml` also names
`agi_es/mace_mh1_latent_subset/` (`features.subset`, resolved like a `run:`): the rows of
the latent CV's per-atom feature store that its CV numbers read, about 4 GB, not released.
The released set holds the joint model and the head under
`data/released/checkpoints/enhanced_sampling/`; `python scripts/link_run.py <its folder>
--root checkpoints/<system>` (and `--model-glob head.pt` for the head) makes a run folder
of each.

The models of `agi_es/` are not in `agi/`: they are the 380 K enhanced-sampling models,
trained on a different system (three phase blocks of AgI at 380 K, one joint model) from
the 400 K per-phase entropy models in `agi/`. Each export config names its model
explicitly, `run: agi_es/agi_joint_kag14_mh1_380` and `checkpoint:
best-epoch007-loss-6.8509.ckpt` (`experiments/es_agi/configs/export.yaml`); no "best
checkpoint" rule chooses one.

**Training.** The shipped train configs of AgI
(`experiments/entropy_agi/configs/train_*.yaml`) and Li3PS4
(`experiments/entropy_lps/configs/train_alpha_Li_300K.yaml`) say
`checkpoint_dir: checkpoints/agi` and `checkpoint_dir: checkpoints/li3ps4`; the joint
model's (`experiments/es_agi/configs/joint_cv.yaml`) says `checkpoints/agi_es`, and its
smoke (`ENTROVAMP_SMOKE=1`) writes under
`checkpoints/<system>/_smoke/`. `checkpoint_dir` is relative to the working directory
(not to the data root), and `02_train.sh` runs from the repository root; running
`entrovamp train -c <config>` by hand, do it from the repository root too, or pass
`--set checkpoint_dir=<absolute path>`. Training writes `models/`,
`training_config.yaml` and `train.log`; `entrovamp encode` into the folder adds
`encode_cache/` and the empty `diagnose/` and `entropy/` the reports then default into.
The quickstart does not write under `checkpoints/`: it is self-contained, and
builds its run folder in the same layout under
`experiments/quickstart/_work/checkpoints/agi/<run>/` (linked as `_work/run`), so its
entropy and diagnosis default into that folder like any other.

**Naming a run folder in a config.** An `entrovamp export-cv` config names its model by
run folder: `run: <system>/<run>` resolves under `checkpoints/`
(`entrovamp.paths.resolve_run`; `ENTROVAMP_RUNS` moves the root), `checkpoint:` is the
file name in its `models/`, and the export manifest records both. Any other config names
a run folder like any other path it reads: relative to the data root, or absolute. For a
run folder under `checkpoints/`, either point the data root at that folder
(`ENTROVAMP_DATA=$PWD/checkpoints`, then `run_dir: agi/<run>/encode_cache`) or give
`run_dir` as an absolute path; with no data root configured, relative paths resolve under
`data/tiny/`, not there.

**The data root's `checkpoints/`.** The AgI entropy configs read their models from
`$ENTROVAMP_DATA/checkpoints/checkpoints_AgI/...` (`run_dir`): a tree under your data root,
not the repository's `checkpoints/`. `link_run.py <run> --root checkpoints/agi` makes a run
folder in the repository whose files point to such a run.
