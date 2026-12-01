# Joint models

A joint model is one per-atom state model trained on unbiased runs of several phases at
once. Its state probabilities define the collective variables (CVs) of the
enhanced-sampling experiment, `experiments/es_agi/`.
This page says what a joint model is, how to build its dataset from your own `md/` runs,
how to train one, and what the paper's joint models are.

## The joint model

Each phase contributes one unbiased run, called a block. Each phase also owns a
contiguous group of the head's states. The experiment's `system.yaml` says both:
`blocks` lists the phase of each block in block order, and `phase_partition` lists the
states each phase owns. Class $c$ is block $c$. For AgI
(`experiments/es_agi/system.yaml`):

```yaml
blocks:
  - {phase: alpha, npz_block: 0}
  - {phase: cubic, npz_block: 1}
  - {phase: hcp,   npz_block: 2}
phase_partition:
  alpha: [0, 1, 2, 3, 4]
  cubic: [5, 6, 7, 8, 9]
  hcp: [10, 11, 12, 13]
```

The loss of block $b$ is

$$
L_b = -\mathrm{VAMP2}_b + \lambda_{\rm CE}\,\mathrm{CE}_b,
\qquad
\mathrm{CE}_b = -\Big\langle \log \max\Big(\sum_{k \in C_b} p_{ik},\ \epsilon\Big) \Big\rangle_i ,
$$

where $p_{ik}$ is the probability atom $i$ puts on state $k$, $C_b$ is the class of
block $b$, and $\epsilon$ is `loss.ce_eps`. The average runs over the atoms of the
head's element in every frame of the block's batch: the first frames of the
time-lagged pairs, and also the second frames under `loss.ce_endpoints: both`. The
objective is the mean of $L_b$ over the blocks. The cross-entropy sees only the mass on the block's own class. It never
says which state inside the class an atom should use; VAMP-2 decides that. $\lambda_{\rm CE}$
is `loss.lambda_ce` (1 in every paper model).

Use a joint model when you want CVs that tell phases apart: the floored-KL class CVs of
AgI (one per phase, each near zero in its own basin). The entropy pipeline (`entrovamp
entropy`) trains one model per phase and does not need one.

## The two objectives

| `loss.vamp2` | batches | VAMP-2 | atom counts | paper model |
| --- | --- | --- | --- | --- |
| `per_block` (default) | one sub-batch per block | per block; the objective is the mean of $L_b$ over blocks | may differ between blocks | AgI GNN, AgI latent head |
| `pooled`, with `data.mix_blocks: true` | one batch of pairs drawn from all blocks | one VAMP-2 over the whole mixed batch, plus the CE of every pair against its own block's class | must be equal | none |

`pooled` and `data.mix_blocks: true` go together; the runner refuses either without the
other (`tests/unit/test_joint_pooled.py::test_committed_pooled_requires_mix_blocks`), and
refuses `pooled` on blocks of different atom counts
(`tests/unit/test_joint_pooled.py::test_committed_unequal_atom_counts_are_refused`). The
per-block objective never mixes blocks in one covariance, because the blocks are
separate trajectories.

## The cross-entropy conventions

Two keys set how the CE is measured:

* `loss.ce_endpoints`: `t` scores the first frame of each time-lagged pair; `both`
  scores both frames.
* `loss.ce_eps`: the floor under the logarithm.

| paper model | config | `ce_endpoints` | `ce_eps` |
| --- | --- | --- | --- |
| AgI GNN | `experiments/es_agi/configs/joint_cv.yaml` | `t` | `1.0e-30` |
| AgI latent head | the worked example below | `t` | `1.0e-30` |

The package default is `both` and `1.0e-08`.

Train in `training.precision: 32` or `16-mixed`. Under `16-true` both floors,
`1.0e-30` and `1.0e-08`, round to zero in float16 (smallest normal 6.1e-5, smallest
subnormal 6.0e-8), and an atom with no mass on its class
gives an infinite loss (`phase_class_ce` in `src/entrovamp/models/lit_module.py`).

## Choosing the partition

Give each phase the number of states its own single-phase model supports, and order the
groups as the blocks are ordered.

* **AgI**: $K_{\rm Ag} = 14 = 5 + 5 + 4$ (alpha, cubic, hcp). The research design
  records these as the largest $K$ at which each phase's single-phase model showed no
  negative eigenvalue, from per-phase models at 400 K (the campaign's design notes, not
  released). Iodine has no head (`num_states_per_element: {Ag: 14}`); its
  atoms stay in the graph as neighbours.

For a new system, train one model per phase and pick $K$ with the package's rule
(`entrovamp diagnose`, `states.transition.select_K`: the largest trained $K$ that passes
the `oversplit` and `spectral_gap` checks; `experiments/README.md`). The partition is
part of the CV's definition. A floored-KL CV floors every state outside one phase's
group.

## Building the dataset from `md/` runs

A joint dataset is one `.npz` with one block per phase. Build it from runs of the
repository's `md/` tree. Each `--md-run PHASE=<system>/<run>` adds one block, in the
order the flags are given, and that order must be the order of `blocks` in
`system.yaml`. The run's manifest (`md/<system>/results/manifest.yaml`) gives its files,
type map, frame time and equilibration cut (`t_eq_ps`), so `--type-map`, `--skip-ps`
and `--timestep-fs` are refused with `--md-run`.

The runs must be linked first: copy `md/results_map.example.yaml` to the git-ignored
`md/results_map.yaml`, fill in where the trajectories are on your machine, and run
`python md/link_results.py <system>`. A run that is not linked stops the build with one
line that names it and gives that command. For your own system, `md/README.md` says how
to write a manifest (the results contract). For dumps without a manifest, give each
block as `--dump PHASE=PATH` instead, with `--type-map`, and `--skip-ps` with
`--timestep-fs` for an equilibration cut.

The output is a trajectory file (the AgI one is 1.3 GB on disk, compressed, and about
1.5 GB of arrays once loaded), so write it outside the repository. Below, `$JOINT_DIR` is a folder of yours for it, for example under your data
root. For AgI:

```bash
python md/link_results.py es/agi
python scripts/build_joint_dataset.py \
    --md-run alpha=es/agi/alpha_380K_npt --md-run cubic=es/agi/cubic_380K_npt \
    --md-run hcp=es/agi/hcp_380K_npt --out "$JOINT_DIR/agi_joint.npz"
```

`--max-frames N` keeps the first $N$ frames of every block, for a quick check. The full
AgI build reads three dumps of about 3 GB each.

Blocks may hold different numbers of atoms. In AgI the alpha and cubic blocks hold 512
atoms and the hcp block 432 (`md/es/agi/results/manifest.yaml`). The model is built on
block 0's cell, the cell the exported CVs run on. Every other block runs through the
same weights with its own atom list (the ragged path), so the per-block objective
trains the 432-atom block as it is. No exported CV can be fed the 432-atom cell.

The builder writes `block_names` into the file, and the runner refuses to train when
they are not the phases of `blocks` in the same order. Rebuilt from the paper's `md/`
runs, the blocks are bitwise equal to the archived training sets.

The file holds, for block $b$ in flag order: `positions_{b}` ($F_b$, $N_b$, 3) float32,
Cartesian, atoms in dump-id order; `boxes_{b}` ($F_b$, 3, 3) float32, the per-frame cell,
rows the lattice vectors; `z_{b}` ($N_b$,) int64 atomic numbers; and over all blocks
`phase` (one int8 code per block, equal to the block index), `block_names` (the phase
names, so that code and phase pair checkably when the file is read), `lengths` (int64,
$F_b$), `stride` (an int64 scalar) and `skip_ps` (a float64 scalar). No run script calls
the builder (`run/01_fetch.sh` links the archived dataset); it rebuilds the archived
dataset from its dumps.

## Training

A joint config names its dataset in `data.npz_path` and its system file in `system:`
(for `blocks` and `phase_partition`). Run `entrovamp train` from the repository root,
because `checkpoint_dir` is relative to the working directory. To train on the file you
built above instead of the archived one:

```bash
entrovamp train -c experiments/es_agi/configs/joint_cv.yaml \
    --set data.npz_path="$JOINT_DIR/agi_joint.npz"
```

A relative `data.npz_path` is read under `$ENTROVAMP_DATA`. The run lands in a new run
folder `<checkpoint_dir>/<task_name>_K..._lag<lag>_seed<seed>_<timestamp>/`, with
`models/`, `training_config.yaml` and `train.log`. The config's `checkpoint_dir` is
`checkpoints/agi_es`. An export config names a
model by that folder, `run: agi_es/<run>`, and by its checkpoint
file; the export looks for run folders under `$ENTROVAMP_RUNS`, else the repository's
`checkpoints/`. `entrovamp train` does not read `$ENTROVAMP_RUNS`: if you set that
variable, train with `--set checkpoint_dir="$ENTROVAMP_RUNS/agi_es"` so
the export finds the run. The export never picks a checkpoint by itself: name the file.

The experiment's `run/02_train.sh` trains its config. With `ENTROVAMP_SMOKE=1` it runs
two short epochs of the same config into `checkpoints/agi_es/_smoke/`, which shows the
chain starts on the real dataset. It needs
`ENTROVAMP_DATA` (the archived dataset):

```bash
ENTROVAMP_SMOKE=1 bash experiments/es_agi/run/02_train.sh
```

### Worked example: a head on precomputed features

`model.encoder_type: features` trains a head on per-atom features you computed
elsewhere (a frozen foundation-model encoder, for example) instead of the graph
network. `data.features_dir` holds one `block<b>_<El>.npy` file per block, shaped
(frames, atoms of the element, features), in the order of the npz's blocks. The head
standardises each feature with the training split's mean and standard deviation, then
applies a SiLU MLP and a softmax. The package never computes features.

This is the paper's latent head, `kag14_380_mlp64`, written as a package config: the
campaign's head config key for key; only the spelling differs.

```yaml
# configs/joint_head.yaml, beside experiments/es_agi/system.yaml
system: ../system.yaml          # blocks and phase_partition: [5, 5, 4]
checkpoint_dir: checkpoints/agi_es
data:
  npz_path: enhanced_sampling/AgI_380K/datasets/agi_joint_mh1_380.npz
  features_dir: features_agi_380    # block0_Ag.npy, block1_Ag.npy, block2_Ag.npy
  lag: 30                           # frames, 0.3 ps
  val_frac: 0.1
  test_frac: 0.1
model:
  encoder_type: features
  num_states_per_element: {Ag: 14}
  features: {dim: 1024, hidden: [64], sd_floor: 1.0e-06}
loss:
  vamp2_eps: 1.0e-06
  lambda_ce: 1.0
  ce_endpoints: t
  ce_eps: 1.0e-30
training:
  task_name: kag14_380_mlp64
  seed: 42
  batch_size: 16                    # per block
  num_epochs: 40
  learning_rate: 1.0e-3
  weight_decay: 0.0
  lr_warmup_epochs: 3
  anneal_epochs: 37
  eta_min: 1.0e-06
  gradient_clip_val: 1.0
  precision: 32
```

| research key | here |
| --- | --- |
| `run_name` | `training.task_name` |
| `data.latents_dir` | `data.features_dir` |
| `data.batch_size` (per block) | `training.batch_size` (per block) |
| `model.K` | `model.num_states_per_element` |
| `model.latent_dim`, `model.hidden`, `model.sd_floor` | `model.features.dim`, `.hidden`, `.sd_floor` |
| `train.state_partition` | `phase_partition` in `system.yaml` |
| `train.lambda_ce` | `loss.lambda_ce` |
| `train.lr`, `train.max_epochs` | `training.learning_rate`, `training.num_epochs` |
| `train.seed`, `train.weight_decay`, `train.lr_warmup_epochs`, `train.anneal_epochs`, `train.eta_min`, `train.gradient_clip_val`, `train.precision` | the same names under `training.` |
| `data.npz_path`, `data.lag`, `data.val_frac`, `data.test_frac`, `loss.vamp2_eps` | the same keys |
| `train.limit_train_batches: null` | left out: no limit is the default |
| the trainer's fixed CE (first frame, floor $10^{-30}$) | `loss.ce_endpoints`, `loss.ce_eps` |
| `train.early_stop_patience: 10` | not available: this runner has no early stopping |

The head has 66510 parameters ($1024 \times 64 + 64$ in the hidden layer,
$64 \times 14 + 14$ in the output layer). The paper's feature store (`block{b}_Ag.npy`, one
row of 1024 float16 channels per Ag atom and frame of the joint npz, about 119 GB) is not
released; the trained head is.

A head trained this way is exported as the paper's is: `entrovamp export-cv -c <config>`
with a `features:` section naming the feature subset (`subset`), the training run
folder (`head_run`) and the file in it (`head`), as
`experiments/es_agi/configs/export_latent.yaml` does for the paper's `head.pt`. The
export reads either that research `head.pt` or the checkpoint `entrovamp train` writes,
and takes the train / validation / test split from where each records it: from the research
`head.pt`'s own `config`, or, for a checkpoint of `entrovamp train`, from the run folder's
`training_config.yaml`.
`tests/unit/test_feature_head.py::test_committed_a_head_trained_by_entrovamp_train_exports`
trains a head one step with `entrovamp train`'s runner on synthetic features and exports
it; the head the export reads back gives the trained head's output, and the exported CV
parameters are checked for their shape only.

## The paper's joint models and their checks

| model | config | objective | archived checkpoint (run folder) |
| --- | --- | --- | --- |
| AgI GNN, $K_{\rm Ag} = 14$ | `experiments/es_agi/configs/joint_cv.yaml` | `per_block` | `best-epoch007-loss-6.8509.ckpt` (`agi_es/agi_joint_kag14_mh1_380`) |
| AgI latent head, $K_{\rm Ag} = 14$ | the worked example above | `per_block` | `head.pt` (`agi_es/kag14_380_mlp64_s42`) |

Every CV and every number of the enhanced-sampling experiments comes from these models,
named explicitly in each export config.

## Limits of a retraining

A full retraining does not land on this model: this runner has no early stopping (the
research AgI run kept epoch 7 of 17) and scores validation on the whole split, and the
states may come out permuted within a class. Compare CVs, not state indices: the basin
means of the model are `cv_export.anchors` in `experiments/es_agi/expected/agi_es380.json`.

## The radial cutoff

The GNN model above uses a hard 5 Å graph cutoff: its config sets no
`model.get.smooth_cutoff`, which defaults to false. It is reproduced as trained, and
its cutoff is not changed.

A hard cutoff makes the CV discontinuous in the positions: it can jump when an atom
pair crosses the cutoff (on one dumped frame of a biased AgI run, moving one pair
$10^{-6}$ Å across the 5 Å cutoff shifts $s_{\rm hcp}$ by $3.84 \times 10^{-3}$).

For a new model that you will bias, set `model.get.smooth_cutoff: true`. It multiplies
the radial basis by a cosine cutoff, so an atom crossing `model.get.max_radius` no
longer makes the encoder's output jump
(`tests/unit/test_encoder_smooth_cutoff.py::test_step_at_cutoff`). It is a different model:
train it from scratch, and do not use it to reproduce the paper.

`entrovamp export-cv` tells you which one you are exporting: for a GNN model with a
hard cutoff it prints one line on stderr saying so, and the manifest of every GNN
export records `smooth_cutoff` and `max_radius` (a feature head has no graph)
(`tests/unit/test_cli.py::test_export_cv_says_when_the_cutoff_is_hard_and_records_it`).
