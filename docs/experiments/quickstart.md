# Quickstart: reference

This page holds the detail of `experiments/quickstart/` that its README leaves out: what
the run prints, notes on the steps, the run folder, your own trajectory line by line,
choosing K and the lag, chunk files of one run, and $S_{\rm vib}$ alone. How to run it is
in `experiments/quickstart/README.md`. Paths without a top-level folder are relative to
`experiments/quickstart/`.

The bundled slice (182 frames, 1.8 ps) only shows that the code runs: its configurational
entropy is undersampled, the tiny model trained on it is not converged, and its diagnosis
says "NOT USABLE", the expected verdict. Real use needs MD of 1 ns or more; this system's
real numbers are `experiments/entropy_agi` (2 ns per phase, 200001 frames; `md/agi/`). The
model stays under `_work/`, not in the top-level `checkpoints/`, and nothing committed is
touched. On a dump of your own, step 6 prints `skipped`.

## Output

`run_all.sh` prints one line per step:

```
01 train:    checkpoint .../_work/checkpoints/agi/quickstart_hcp_KAg4_I1_lag5_seed42_<time>/models/best-epoch002-loss-1.6404.ckpt
02 encode:   state probabilities _work/run/encode_cache/encode_<key>.npz
03 entropy:  S_config = 0.095 J/(K mol Ag) (S_loc, m = 12) -> _work/run/entropy/entropy_Ag.json
04 diagnose: NOT USABLE: failed oversplit, confidence -> _work/run/diagnose/diagnosis.json
05 svib:     S_vib = 66.850 classical, 66.942 quantum J/(K mol atoms) -> _work/svib_hcp.json
06 check:    every file, key and ordering in expected/quickstart.json is there
done in 65 s; outputs under experiments/quickstart/_work/
```

Because the reports default into the run folder, the diagnosis names the checkpoint it is
about and the training lag (from the folder's `models/` and `training_config.yaml`), and
it REUSES step 3's entropy report instead of computing it again (its log says "reused"):
on a real trajectory the entropy is the most expensive step, and `diagnosis.log` then
holds it anyway, `S_pool`, `S_atom`, `S_loc` and the reported `S_config` beside the state
checks.

## Notes on the steps

**Timing.** About a minute on CPU for all six steps (4 torch threads, the environment
`env/setup_env.sh` builds); most of each step is starting Python and importing torch.
`run/env.sh` sets the thread count because torch's default (every core) made the tiny
training 5-10x slower on a shared node than 4 or 8 threads.

**The steps in detail.** Step 1 links the input as `_work/data/traj.dump` and trains a
2.2k-parameter model (lag 5 frames, 3 epochs); besides the run folder it writes the link
`_work/run` and `_work/best_checkpoint.txt`. Step 2 runs `entrovamp encode` with
`--set checkpoint=<step 1's>` and creates the empty `entropy/` and `diagnose/` beside the
encoding. Steps 3 and 4 run with `--set run_dir=<the run folder>/encode_cache`; step 3
names its report after the element of `configs/entropy.yaml` (`entropy_<element>.json`),
and so do step 4's figures (`_work/run/diagnose/<figure>_Ag.png`: per-atom states,
lag-scan eigenvalues, implied timescales, state populations, CK test), which sit beside
`diagnosis.json` and `diagnosis.log`; the printed diagnosis is in
`_work/logs/04_diagnose.out`. Step 5 is `entrovamp svib` with no config; its printed
summary is in `_work/logs/05_svib.out`.

**`run/env.sh`** is sourced by every step: it sets `ENTROVAMP_DATA` to `_work/data` (the
data root every path a config READS is relative to), torch's thread count
(`OMP_NUM_THREADS`, default 4), and the input; the steps run the package with
`ENTROVAMP_PY` (else `PYTHON`, else the first `python` on `PATH`). Each command's own
output goes to `_work/logs/<step>.out` / `.err`. A command that refuses its input (a
missing file, a config value out of range) leaves one line in `.err`; run the step again
with `ENTROVAMP_TRACEBACK=1` exported to get the exception behind it, where there is one,
with its traceback.

**`configs/svib_hcp.yaml`** is step 5 through a config instead of the command, same
settings (`entrovamp svib -c configs/svib_hcp.yaml` with `ENTROVAMP_DATA=_work/data`); the
test checks the two agree value for value. On the bundled slice `entrovamp svib` warns on
stderr (step 5: in `_work/logs/05_svib.err`) that $S_{\rm vib}$ is not converged at this
length: the spectrum's resolution is 2.27 meV, coarser than the 1 meV at which the warning
stops, which takes a record of about 4 ps or more.

**`expected/quickstart.json`** holds structural expectations only: the files are written,
the keys are there, the values are finite, `S_pool >= S_atom`, both `S_vib` kinds are
present and the quantum one is above the classical one, and the diagnosis reused the
entropy report. No value is pinned.

**A dump without velocities.** Only step 5 reads them; what `run_all.sh` does then is in
`docs/reference.md`, "`S_vib` straight from a trajectory".

## The run folder

The model, its encoding and its reports form one run folder, in the layout of
`checkpoints/README.md` (that is what makes the quickstart a template for a real run);
`_work/run` is a link to it:

```
_work/checkpoints/agi/<run>/     <run> = quickstart_hcp_KAg4_I1_lag5_seed42_<time>
  models/*.ckpt                  step 1
  training_config.yaml           step 1: the training lag the diagnosis reads
  train.log                      step 1
  encode_cache/encode_<key>.npz  step 2
  entropy/entropy_Ag.json        step 3
  diagnose/diagnosis.json        step 4, with diagnosis.log and the figures beside it
```

## Your own trajectory

Copy the folder first, so that the bundled example keeps working:
`cp -r experiments/quickstart experiments/<yours>` (anything under
`experiments/*/_work/` is git-ignored); then run `bash experiments/<yours>/run/run_all.sh`.
The input is a LAMMPS text dump with `id type xu yu zu vx vy vz` columns (one file; for
chunk files of one run, see "Chunk files of one run" below). Wrapped `x y z` are read too,
and only step 5 ($S_{\rm vib}$) needs the velocities. Eleven lines, and a twelfth only if
you use the svib config:

1. `run/env.sh`: `INPUT_DUMP=` -- the path of your dump (or `export INPUT_DUMP=...`
   before `run_all.sh`; a relative path is taken from the directory you run from).
2. `system.yaml`: `timestep_fs:` -- fs between SAVED frames (MD timestep x dump interval).
3. `system.yaml`: `type_map:` -- `{LAMMPS type: atomic number}` for every type.
4. `system.yaml`: `phases: hcp: temperature_K:` and `first_shell_cn:` -- your phase's
   temperature and, per element, its crystallographic first-shell coordination number
   counted among atoms of the SAME element: `S_loc` conditions each atom on the
   states of its `m` nearest same-element neighbours, and `m` is this number (Ag in
   hcp-AgI: 12 Ag neighbours). Leave `first_shell_cn` out for a liquid or a superionic
   sublattice. Renaming the phase means renaming `phase: hcp` in the three configs that
   carry it too (`train.yaml`, `entropy.yaml`, `diagnose.yaml`).
5. `system.yaml`: `sieve_frames:` and `start_frac:` -- the decision window (the frames
   training saw: for $n$ frames, `int(train_ratio·n) + int(val_ratio·n)` frames with
   the two ratios of `configs/train.yaml`, each product rounded down
   (`src/entrovamp/data/datamodule.py`), $109 + 18 = 127$ of 182 here; nothing checks this
   number against the training, so recompute it) and the report window (the leading
   fraction dropped as equilibration).
6. `configs/train.yaml`: `num_states_per_element:` -- K per element (below: how K is
   decided). An element you do not model: leave it out; the encoder still sees it as a
   neighbour (graph context), with no state head and no loss term
   (`src/entrovamp/models/head.py`).
7. `configs/train.yaml`: `lag:` -- in frames, and the model block (`dim`, `n_layers`,
   `max_radius`, `max_epochs`; see
   `experiments/entropy_lps/configs/train_alpha_Li_300K.yaml` for a production one).
8. `configs/encode.yaml`: `type_map:` -- the same as `system.yaml`'s (`encode` does not
   read the spec).
9. `configs/entropy.yaml` and `configs/diagnose.yaml`: `element:` -- the mobile element
   whose entropy you want.
10. `configs/diagnose.yaml`: `lag_scan: lag_min:` -- the training lag, in frames.
11. `run/05_svib.sh`: `-T 400 --dt-fs 10` -- your run's temperature and frame spacing
    (`--system` checks `--dt-fs` against `timestep_fs`). For a long record, add
    `--skip-frames N` to drop equilibration and, for a segment average,
    `--segment-frames N` (then the record is streamed, one segment in memory).
12. `configs/svib_hcp.yaml` is not run by `run_all.sh` (step 5 is the command), so it needs
    nothing to run the quickstart. If you use it instead of the command, set its `T_K:`
    and `dt_fs:` to your run's (`dt_fs` must equal `system.yaml`'s `timestep_fs`, which
    the config path checks).

Names only, so that your run folder is not called after AgI: `configs/train.yaml`'s
`checkpoint_dir: _work/checkpoints/agi` (the `<system>` folder) and `task_name:
quickstart_hcp` (the start of `<run>`), and `system.yaml`'s `name:` (error messages
quote it). Step 3 names its report after the element of `configs/entropy.yaml`
(`entropy_<element>.json`), and so do step 4's figures. Step 6 checks the bundled slice
only (`expected/quickstart.json` names Ag and 182 frames); on your dump it prints
`skipped` and passes. `run_all.sh` starts from an empty `_work/`, which deletes the
previous model; to redo one step on the model you have, run that step alone, e.g.
`bash run/04_diagnose.sh` (each step's script works from any directory). On a GPU, set
`accelerator: gpu` in `configs/train.yaml` and `device: cuda` in `configs/encode.yaml`.

## Choosing K and the lag, and reading the result

* **K.** Train the same config at several K and keep the largest K whose diagnosis
  passes `oversplit` and `spectral_gap` (step 4's verdict line): that is the paper's K
  rule, and `states.transition.select_K` applies it to a set of models. The checks and
  their numbers: `docs/contract.md`, section "`diagnose`" (in
  short: `experiments/README.md`, the section of that name).
* **The lag.** The paper's rule (Methods): longer than a vibrational period and shorter
  than the time between hops. It trains AgI at 300 fs (30 frames,
  `experiments/entropy_agi/configs/train_*.yaml`) and Li3PS4 at 180 fs (30 frames of 6 fs,
  `experiments/entropy_lps/configs/train_alpha_Li_300K.yaml`),
  and chooses K by a lag scan from that lag (SI Figs. S5–S9). Step 4's lag scan
  (`implied_timescales_<element>.png`) shows the same for your model; no tool picks the lag.
* **Reading the diagnosis.** The printed verdict (`usable` / `NOT USABLE: failed ...`)
  is the decision; rare states are information, not a failure. The decisive checks
  here are the lag scan's two (`oversplit`, `spectral_gap`) and `confidence`
  (`own_motion` is off for this system); occupancy and the sieve margin are
  information. The diagnosis names the checkpoint (`models/`) and the training lag
  (`training_config.yaml`), and its log carries step 3's entropy, reused (the log says
  so). What each figure shows: `docs/contract.md`, the paragraph "**Figures.**" of
  the section "`diagnose`".
* **Whether the number is converged.** The paper states no criterion, and no step here
  computes block or segment estimates of $S_{\rm config}$; the worked systems use $10^5$
  frames or more (`docs/experiments/entropy_agi.md`,
  `docs/experiments/entropy_lps.md`). What you can compare: the report window always ends at
  the last frame and starts at `start_frac` (or `skip_frames`), so from
  `experiments/quickstart/`,
  `ENTROVAMP_DATA=_work/data entrovamp entropy -c configs/entropy.yaml --set run_dir="$PWD/_work/run/encode_cache" --set start_frac=0.65 --set out=_work/entropy_late.json`
  gives $S_{\rm config}$ on the last 35 % of the frames alone, to set beside step 3's (the
  last 70 %).

## Chunk files of one run

`entrovamp svib` takes them all in run order and joins them, dropping a repeated restart
frame (`run/05_svib.sh`: list them where `"$INPUT_DUMP"` is). The other steps read the
files `system.yaml`'s `files:` and `configs/encode.yaml`'s `xyz_files:` name under
`_work/data`: link each chunk there in `run/01_train.sh`, list them in both, and set
`contiguous: true` in `system.yaml` and `configs/encode.yaml`'s `data:`.

## $S_{\rm vib}$ alone

You do not need any of this: `entrovamp svib md.dump -T 300 --dt-fs 10 --type-map
1:Li,2:P,3:S --out report.json` is the whole thing (top-level `README.md`).
