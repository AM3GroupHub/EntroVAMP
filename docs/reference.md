# Package and command line

This page holds the reference of the package `entrovamp`: its modules, the entropy
estimators, every subcommand of the command line, the `S_vib` command in full, the
enhanced-sampling layer and the traps of writing a script of your own. Where the
package looks for data is `docs/data.md`.

The package holds the method; the `experiments/` tree holds the systems it was run on;
the `figures/` tree beside it holds the paper's figures and the plot-ready arrays they
read. Nothing system-specific lives in the package: a trajectory, a phase, an element
map or a temperature belongs to an experiment's `system.yaml`, so the same code runs on
a system it has never seen.

## Package contents

```python
from entrovamp.data      import parse_lammps_dump, TimeLaggedDataModule, EncodeCache
from entrovamp.models    import GETEncoder, PerElementHead, PerSiteVAMPNet
from entrovamp.entropy   import core, conditional, assembly
from entrovamp.states    import transition
from entrovamp.thermo    import vacf_vdos, s_vib
from entrovamp.cv        import build_entropy_cv, export_torchscript, write_plumed
from entrovamp.es        import colvar, lammps_frames
```

| module | role |
| --- | --- |
| `data` | LAMMPS dumps (one file, the chunk files of one run joined, or a frame-at-a-time stream) and extended XYZ, time-lagged datasets, the encode cache |
| `geometry` | minimum image and wrapping, orthorhombic **and** triclinic |
| `models` | GET encoder + per-element softmax head, trained with a VAMP-2 loss. In a `train` config, `model.get.cutoff_inner` (with `model.get.smooth_cutoff: true`) gives each edge full weight up to that radius and a cosine switch to `model.get.max_radius`. Joint training on several phases adds a cross-entropy on each phase's states (`docs/joint_model.md`), and `model.encoder_type: features` trains a head on precomputed per-atom features (`FeatureHead`) instead of the GET encoder |
| `train` | the training runner and the checkpoint convention |
| `entropy` | `S_pool`, `S_atom`, the sieve, `S_loc` at the given `m`, and the `S_config` assembly |
| `states.transition` | soft and hard transition matrices, their eigenvalues over a lag scan, the spectral-gap test, and the rule for K (`select_K`): the largest trained K that passes `oversplit` (the smallest eigenvalue of the soft transition matrix never below -0.02 at a lag of the scan up to 10 ps) and `spectral_gap` (no two consecutive implied timescales at the training lag differing by more than `gap_max` = 200), and the own-motion and confidence checks when their results are supplied (`docs/contract.md`) |
| `thermo` | VDOS from a trajectory (**per atom**: `∫g dE = 3`), and `S_vib` from the classical and the quantum harmonic oscillator: every report carries both; the headline is the classical one (the reference that pairs with classical-MD energies) unless `kind: quantum` is stated |
| `cv` | export a trained model as a collective variable (softmax entropy, floored-KL class CVs); PLUMED decks; biased MD |
| `es` | readers the enhanced-sampling analyses share: PLUMED COLVAR, LAMMPS dump frames |

## The estimator ladder

For each element, on hard state labels:

* `S_pool` — entropy of the pooled state marginal
* `S_atom` — mean of the per-atom entropies (`S_pool >= S_atom`, by Jensen)
* `S_loc` — per-atom entropy conditioned on the count vector of the `m` nearest
  neighbours, site-free. `m` is an input (the config's `m`, else `first_shell_cn` in
  `system.yaml`), never chosen from the data; the report also tabulates `S_loc` over a
  fixed `m` grid as information (`m_scan`)
* the sieve — report `S_loc` when `(S_pool - S_atom)/S_pool > 0.003` **and**
  `R (S_pool - S_atom) > 0.01 J/(K mol)`, else `S_atom`. The two thresholds are
  configuration (`sieve_thresh`, `sieve_floor_J`: config keys, or per element in
  `system.yaml`, on a phase or for the whole system) and default to these values.
  A phase's entry wins over the system-wide one, per element. To keep an element on
  `S_loc` at every temperature, set both to 0: with the relative gate alone at 0, the
  absolute floor still decides any point whose gap is under it
* `S_config = sum_e w_e S_config^(e)`

Copy-paste runnable on a bare clone: `agi_hcp_400K` is the run bundled in
`data/tiny`, which is where the data root falls back to when nothing else is set.

```python
from entrovamp.data import EncodeCache, select_window
from entrovamp.entropy.pipeline import entropy_report

cache = EncodeCache("agi_hcp_400K")          # the bundled run
w = select_window(cache.n_frames)            # drops the first 30% by default
report = entropy_report(cache.states[w], cache.positions[w], cache.cell[w],
                        K=cache.K, m=12)  # S_loc at the hcp first shell
print(report["S_config"], report["estimator"])
```

`tests/test_tiny_data.py::test_the_readme_quickstart_runs_verbatim` executes that
block as it is written here, extracted from this file, so editing the snippet
without editing the code turns the suite red.

## Command line

Each subcommand takes one YAML file, so a run is a file rather than shell history:

```bash
entrovamp train     -c configs/train.yaml
entrovamp encode    -c configs/encode.yaml     # trajectory -> state probabilities
entrovamp entropy   -c configs/entropy.yaml    # probabilities -> S_config
entrovamp diagnose  -c configs/diagnose.yaml   # are these states usable? (the gate)
entrovamp svib      -c configs/svib.yaml       # velocities -> S_vib, classical and quantum
entrovamp export-cv -c configs/cv.yaml         # checkpoint -> TorchScript / metatomic
entrovamp plumed    -c configs/plumed.yaml     # -> a metadynamics deck
entrovamp deck      -c configs/deck.yaml       # -> a deck: METAD, or a path CV (kind: path)
```

`train`, `encode`, `entropy`, `diagnose` and `svib` are the entropy pipeline; `export-cv`,
`plumed` and `deck` are the enhanced-sampling one.
`entrovamp svib` reports the classical and the quantum `S_vib` from one spectrum, and `--kind` picks which one is the headline
(the key table and the precedence are in `docs/contract.md`); it is also the one
subcommand that runs without a config, straight on trajectory files (below, "`S_vib`
straight from a trajectory"). Relative paths follow
one rule, with `encode` the one exception (`entrovamp --help` states both).
`entrovamp diagnose` decides whether a run's states are usable on four checks, each of
which fails the run: `oversplit` (the smallest eigenvalue of the soft transition matrix
goes below -0.02 at any lag of the scan up to 10 ps), `spectral_gap` (two consecutive
implied timescales at the scan's first lag, the training lag: their ratio exceeds
`gap_max` = 200), `confidence` (the normalised confidence is below `conf_thresh` =
0.07), and `own_motion`, which an experiment switches on per element (Li3PS4: S and P,
300 ps window) and which fails when two states merge. The two eigenvalue checks need
a `lag_scan` block in the config, which gives `lag_min`, the shortest lag in frames
(normally the run's training lag; the frame spacing is the config's `dt_ps`, else the
spec's `timestep_fs`); without it they are `not run` and the verdict says so. States
below 1 % occupancy are listed as rare states, as information only. The removed keys
`dead_occupancy`, `dead_states_fail` and `gap_warn` are refused with a pointer to
what replaced them. The checks, their keys and their output are in
`docs/contract.md`.
A `train` config with `init_from: <checkpoint>` starts from that checkpoint's weights; a
per-element head whose number of states differs (e.g. K to K + 1) starts fresh, and a
shape mismatch anywhere else raises.

`ENTROVAMP_TRACEBACK=1` turns a command's one-line refusal back into its exception and
traceback.

## `S_vib` straight from a trajectory

One command, no config file: a LAMMPS text dump with `vx vy vz` columns (or the chunk
files of one run, in run order), the run's temperature, the time between SAVED frames
(MD timestep x dump interval), and which element each LAMMPS type is. On the bundled
182-frame example:

```bash
entrovamp svib data/tiny/hcp-AgI-400K-slice.dump -T 400 --dt-fs 10 --type-map 1:Ag,2:I --out svib.json
```

It prints the classical and the quantum `S_vib` per mole of atoms and in k_B per atom,
`F_vib`, `U_vib`, the zero-point energy, what the spectrum was built from, and a line of
advice when `g(0)` is not small (diffusion counted as vibration); `svib.json` gets the
full report, with every setting marked `stated` or `default`. A spectrum coarser than 1 meV
(`svib.DE_WARN_EV`; a window, or one segment, shorter than about 4.1 ps, whatever the frame
spacing, since the resolution is $h$ over the window's length) gets a one-line warning; the
report is unchanged. The defaults: the
classical oscillator as the headline, the exact quadrature from E = 0, one Hann window,
centre of mass removed, standard atomic weights (`--mass` overrides). A frame whose
step is not after the last one kept (a restart frame written twice, an overlap) is
dropped and counted; a gap is refused. `--skip-frames N` starts at frame N of that
record (to drop equilibration); `--segment-frames N` averages over N-frame segments and
then reads the trajectory as a stream, one segment in memory. When the run has an
experiment's `system.yaml`, pass `--system system.yaml` instead of `--type-map`: it gives
the type map and checks `--dt-fs` against its `timestep_fs`. `entrovamp svib --help`
lists the rest. The same from Python:

```python
from entrovamp.svib import svib_from_trajectory
r = svib_from_trajectory("data/tiny/hcp-AgI-400K-slice.dump", T=400, dt_fs=10, type_map={1: "Ag", 2: "I"})
print(r["classical"]["S_J_per_mol_K_of_dos"], r["quantum"]["S_J_per_mol_K_of_dos"])
```

On the bundled 182-frame slice (1.8 ps) these are the commands, not a result: 1.8 ps
gives no physical number.

In the whole workflow of `experiments/quickstart/` (`bash experiments/quickstart/run/run_all.sh`),
only step 5 (`S_vib`) reads velocities: on a dump without `vx vy vz` columns, `run_all.sh`
stops there with one FAILED line and exit status 1, and step 6 does not run; run
`run/01_train.sh` to `run/04_diagnose.sh` alone instead.

## Enhanced sampling

`entrovamp.cv` exports a trained model as a collective variable. TorchScript
export needs only torch. The PLUMED-loadable metatomic export needs metatomic, and
running it needs a PLUMED built with the metatomic module. `env/setup_env.sh` builds
both into the one environment, so training, export, deck, driver check and analysis
run under one interpreter. `docs/env_es.md` has the build. The whole chain,
up to a `plumed driver` run that reads the exported model, is checked by
`scripts/check_plumed_export.py`.

The paper's enhanced-sampling result is the experiment `es_agi` (AgI at 380 K:
20 metadynamics runs biasing $h_\alpha$, a floored-KL class CV of a joint GNN model, and
32 runs of a second campaign biasing $h_\alpha$ on frozen MACE-MH-1 latent features; the
products of Fig. 4, Extended Data Figs. 1 and 2 and Tables S6 and S7). It runs in five
steps, `01_fetch`, `02_train`, `03_export`, `04_deck` and `07_md`: link the inputs, train
(the full config, or two short epochs with `ENTROVAMP_SMOKE=1`), export the CVs, write
the decks and launch one biased run; `es_agi` adds `08_mliap_latent.sh` and
`09_md_latent.sh` (the latent campaign's in-model file and one launch with it) and
`10_analyze_run.sh` (the census's rule on one run folder of yours). The launch step needs a LAMMPS build with
KOKKOS, ML-IAP, PYTHON and PLUMED, the potential (named by its checksum, not shipped)
and an `ENV_SETUP` script that gives the engine its libraries, `PLUMED_KERNEL` and the
Python it was built against (`MLIAPPY_PYTHON` or `PYTHONHOME`); it checks that Python
before it stages anything (`docs/env_es.md`, "The engine's Python"). The released
checkpoints under `data/released/` serve the export, the decks and a launch.

For a short run without PLUMED, `entrovamp.cv.BiasedCalculator` adds a
well-tempered bias to any ASE calculator.

### Joint models

The CVs come from a joint model: one state model trained on unbiased runs of several
phases, each run a block, each phase owning a group of the head's states
(`phase_partition` in the experiment's `system.yaml`). The loss of a block is
$-\mathrm{VAMP2} + \lambda_{\rm CE}\,\mathrm{CE}$, where the cross-entropy is measured on
the probability mass the head puts on the block's own phase. Two objectives exist:
`loss.vamp2: per_block` (the default; blocks may hold different numbers of atoms; the
AgI models) and `loss.vamp2: pooled` with `data.mix_blocks: true` (one VAMP-2 over
batches that mix the blocks; no paper model). `scripts/build_joint_dataset.py --md-run
PHASE=<system>/<run>` builds the dataset from the runs of `md/es/agi/`
(e.g. `--md-run alpha=es/agi/alpha_380K_npt`; `docs/joint_model.md`), one flag per block in class order, and `entrovamp train` trains it into the config's
`checkpoint_dir`, `checkpoints/agi_es/`.

`docs/joint_model.md` covers what a joint model is, how to choose the partition, the
cross-entropy conventions of each paper model, a worked config for a head on
precomputed features, and what a retraining cannot reproduce: no full retraining was
run for this release. The paper's models use a hard radial cutoff
and are reproduced as trained; for a new model you will bias, set
`model.get.smooth_cutoff: true`.

## A script of your own that parses a dump

`parse_lammps_dump` uses a forkserver/spawn process pool for files above a few
thousand frames, because a `fork` pool deadlocks once torch has been imported and
the encode path imports torch. Both of those start methods **re-import your
`__main__`**, so a plain script needs the usual guard:

```python
def main():
    traj = parse_lammps_dump(path, type_map={1: 47, 2: 53})
    ...

if __name__ == "__main__":      # without this, every worker re-runs the script
    main()
```

Omit it and each worker re-executes your file and starts its own parse. It costs
nothing in a test (pytest already runs under a guard) and no test can catch it, which
is why it is written here. Passing `n_workers=1` avoids the pool entirely.

Paths inside a config resolve against the **data root** (`docs/data.md`), not the
repository:

```yaml
run_dir: agi_hcp_400K              # correct
run_dir: data/tiny/agi_hcp_400K    # wrong: becomes data/tiny/data/tiny/...
```
