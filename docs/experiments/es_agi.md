# es_agi: the reference page

This page holds the detail of the AgI enhanced-sampling experiment, `experiments/es_agi/`:
the CV, the path of a run of your own, the products, the analysis tool and the steps. How
to reproduce it is in the experiment's README (`experiments/es_agi/README.md`). A path with
no top-level folder (`run/`, `configs/`, `expected/`, `analysis/`, `system.yaml`,
`_export/`, ...) is under `experiments/es_agi/`.

The paper's values: `expected/agi_es380.json` (the 44 GNN runs) and
`expected/agi_es380_latent.json` (the 48 latent runs).

Three floored-KL class CVs, `s_alpha` (the paper's $h_\alpha$), `s_cubic` and `s_hcp`,
exported from one joint $\alpha$ / cubic / hcp VAMPnet, bias 44 well-tempered metadynamics
runs (MACE-MH-1, matpes-r2scan) out of superionic $\alpha$-AgI. A second campaign of 48 runs
biases CVs on frozen MACE-MH-1 latent features (the latent campaign). The runs biasing a
path CV, 24 of the 44 and 16 of the 48, are measured here but not in the paper: Table S6
(`tab:es`) and Table S7 (`tab:es_products`) hold the paper's 20 runs with the GNN CVs and
32 with the latent ones, all biasing $h_\alpha$. The figures and tables are drawn by
`figures/fig4_agi_es/`, `figures/ed1_sd_gallery/`, `figures/ed2_agi_es_latent/` and
`figures/si/tab_es*/`.

**The MD runs are not released.** What is released (`data/README.md`), in the repository
under `data/released/`, is the joint checkpoint and its training config, the latent
campaign's state head, the three CV files exported by this repository from that checkpoint,
and the start configuration of the runs.

## The joint model

One model, 14 states of the Ag head split into an $\alpha$, a cubic and an hcp block,
trained on three unbiased 380 K runs at once. What a joint model is, its objective, the
partition and what a retraining can and cannot reproduce are on one page,
`docs/joint_model.md`. The AgI config is `configs/joint_cv.yaml`; the model every number
here uses is the archived checkpoint `agi_joint_kag14_mh1_380/best-epoch007-loss-6.8509.ckpt`,
named in `configs/export.yaml`. The AgI part of retraining is the last section of this
file.

## The CV, and its sign

`s_<phase>` is the mean over the 256 Ag atoms of $D_{\rm KL}(p_i \,\|\, q^\epsilon)$,
where $p_i$ is the Ag head's softmax over $K = 14$ states and $q^\epsilon$ is that phase's
reference distribution with every state outside its class block floored at $\epsilon$
(`entrovamp.cv.floored_kl`). **Each CV is near 0 in its own basin and high elsewhere.**
So `s_alpha` is about 0.150 in $\alpha$ and about 4 elsewhere (4.106 in cubic, 3.677 in
hcp; basin means of `expected/agi_es380.json` `cv_export.anchors`; ceiling
$-\log 0.01 = 4.6052$): it goes UP as a run leaves $\alpha$, the direction the $h_\alpha$
deck biases it, while `s_hcp` and `s_cubic` go DOWN as a run approaches their own basins.

| phase block | npz block | atoms | route for $q_{\rm ref}$ | $\epsilon$ | ceiling (nats) | states |
| --- | --- | --- | --- | --- | --- | --- |
| alpha | 0 | 512 (256 Ag + 256 I) | registered supercell | 0.01 | 4.6052 | 0–4 |
| cubic | 1 | 512, same ordering | registered supercell | 0.003 | 5.8091 | 5–9 |
| hcp | 2 | 432 (216 + 216) | ragged-N z-path | 0.0001 | 9.2103 | 10–13 |

Every exported file runs on the checkpoint's registered 512-atom cell only: the hcp
reference is MEASURED through the z-path, but no exported CV can be fed a 432-atom
cell. Every run starts in $\alpha$, so that is the cell the runs ran.

## The path, run end to end

The commands run from the repository root, with the package installed
(`docs/install.md`) and these variables set; `run/reproduce.sh` runs the same steps after a
preflight.

| variable | item | read by |
| --- | --- | --- |
| `ENTROVAMP_LMP` | a LAMMPS with KOKKOS (CUDA), ML-IAP, PYTHON and PLUMED (`env/build_lammps.sh`, `docs/env_es.md`) | `run/07_md.sh` |
| `ENTROVAMP_POTENTIAL` | the MACE-MH-1 matpes-r2scan ML-IAP export named by its SHA-256 in `system.yaml` (`es.md.potential`); not shipped | `run/07_md.sh` |
| `ENV_SETUP` | a script sourced for the engine only (library paths, `PLUMED_KERNEL`, the engine's Python as `MLIAPPY_PYTHON` or `PYTHONHOME`); needed unless the first `python3` on `PATH` is the engine's own, or you export `MLIAPPY_PYTHON` yourself | `run/07_md.sh` |
| `ENTROVAMP_PY` | the package's interpreter, when it is not the `python` on your `PATH` | every `run/` step |
| `RUNS_OUT` | a folder of yours for the launch | `run/07_md.sh` |

### 1. The released models and the decks

```bash
bash experiments/es_agi/run/01_fetch.sh
bash experiments/es_agi/run/04_deck.sh
```

`01_fetch.sh` checks the released files against `data/released/manifest.json`, links the run
folders `checkpoints/agi_es/agi_joint_kag14_mh1_380/` and
`checkpoints/agi_es/kag14_380_mlp64_s42/` to them (`scripts/link_run.py`; a run folder
holds links, never copies) and the launch's start configuration in `md/es/agi/results/`.
`04_deck.sh` writes the three decks into `_deck/` from the recorded basin anchors.

### 2. One launch

```bash
NTHERMO=100 NSTEPS=500 bash experiments/es_agi/run/07_md.sh halpha_s20
```

One run of the $h_\alpha$ deck with this repository's deck (`_deck/`) and the released CV
files, from the campaign's start configuration (the `start_data` companion of `md/es/agi`
run `alpha_380K_npt`), here with 100 steps of unbiased thermalisation and 500 biased steps
(20 hills at `PACE=25`). With the defaults (`NTHERMO=10000`, `NSTEPS=1000000`) it is the
campaign's run command for command; that is about 15 h on one A100. The run folder
`$RUNS_OUT/es380_agi_halpha_s20/` gets `launch.json`, the SHA-256 of everything the launch
read. A failed launch still leaves a non-empty run folder, which the next launch refuses:
remove it, or use a new `RUNS_OUT`.

**The engine's Python comes from `ENV_SETUP`.** The engine starts its embedded Python
(the ML-IAP Python it was built with, for `pair_style mliap unified`) without setting a
home, so on its own Python takes as its prefix the folder of the first `python3` on the
engine's `PATH`; with the package's environment first on `PATH`, the engine stops while
loading the potential with `ModuleNotFoundError: No module named 'lammps'`. `run/07_md.sh`
therefore sets the engine's Python itself (`docs/env_es.md`, "The engine's Python"):

* it drops the caller's `PYTHONHOME`, `PYTHONPATH` and `VIRTUAL_ENV` before it sources
  `ENV_SETUP`; `PATH` is passed on unchanged, but the exported `PYTHONHOME` decides the
  engine's prefix;
* `ENV_SETUP` must name the Python the engine was built against: `MLIAPPY_PYTHON`
  (the script exports that interpreter's prefix as `PYTHONHOME`), or `PYTHONHOME`
  itself. An `MLIAPPY_PYTHON` exported by the caller works too; a `PYTHONHOME` of the
  caller is dropped. The `env_lmp.sh` that `env/build_lammps.sh` writes sets both. With
  neither, the first `python3` on the engine's `PATH` is checked and used as the engine
  finds it;
* that interpreter must import `lammps` and `torch`, or the script refuses before it
  stages anything, in a dry run too, with one line that names the interpreter and says
  what to set; `launch.json` records it (`engine_python`).

### 3. The analysis of the run

```bash
bash experiments/es_agi/run/10_analyze_run.sh "$RUNS_OUT/es380_agi_halpha_s20" --plot
```

First conversion, stacking and product of the run, by the census's own rule, and its
diagnosis page ("Analysing a run of your own", below).

## The decks for all 44 runs

`configs/deck_{halpha,path_hcp,path_cubic}.yaml` transcribe the three decks the campaign's
runs ran: 20 $h_\alpha$, 20 path toward $\beta$ (`path_hcp`) and 4 path toward $\gamma$
(`path_cubic`); every directive line is identical token for token, number spellings
included, to the deck of every run of its flavour; only comments differ. The path decks
are computed from the recorded basin anchors (`configs/export.yaml` `anchors_recorded`) by
`entrovamp.cv.path.recalibrate`, and their every number equals
`configs/path_recalibration_380.json`, copied from the campaign: COMBINE coefficients
and parameters, tube half-widths (0.08 / 0.11, config inputs), $\kappa$, the hill width
and the grid. The $h_\alpha$ deck is `write_plumed` with `s_hcp` loaded as a printed
monitor. The latent campaign's decks are `configs/deck_*_latent.yaml`.

## The latent campaign's in-model file

The 48 latent runs did not use PLUMED for their bias. Each ran one ML-IAP model file,
loaded by `pair_style mliap unified <file> no` after an unbiased thermalisation with the
plain potential: the MACE-MH-1 matpes-r2scan export, the latent head with the three floored
references, and the code that applies the bias of the deck named by `MLES_DECK`
(`src/entrovamp/models/feature_mliap.py` states the runtime contract). The file is not
shipped: `run/08_mliap_latent.sh` rebuilds it from the potential export and the released
head, and writes the three latent decks into `_deck_latent/`; `run/09_md_latent.sh`
launches a run with it.

## Products as the paper defines them

A run's product is read from the stacking of its close-packed iodine layers in five
frames between 5 and 50 ps after its first conversion (`analysis/stacking.py`): the
shortest repeating sequence of h and c layers found most often classes it as $\beta$
if all layers are h, as $\gamma$ if all are c, and as stacking-disordered (sd)
otherwise; a run that never converts is "none" (`analysis/products.py`). First
conversion: the first sample, every 5 ps, at which the iodine sublattice's a-CNA bcc
fraction is below 0.2 for every sample of the next 20 ps. The class comes from first
conversion first, so an unconverted run is "none" whatever its end window shows.

The 44 GNN runs (`expected/agi_es380.json` `products_by_cv` and `runs_by_cv`; the
$h_\alpha$ row equals its `published` block, the manuscript's products table and main
text; the path-CV rows are measured, not in the paper):

| CV biased | runs | sd | $\beta$ | $\gamma$ | none |
| --- | --- | --- | --- | --- | --- |
| h_alpha | 20 | 18 | 1 | 1 | 0 |
| path alpha->beta | 20 | 14 | 1 | 2 | 3 |
| path alpha->gamma | 4 | 4 | 0 | 0 | 0 |

The 48 latent runs (`expected/agi_es380_latent.json`; the $h_\alpha$ row equals its
`published` block, the products table's latent row):

| CV biased | runs | sd | $\beta$ | $\gamma$ | none |
| --- | --- | --- | --- | --- | --- |
| h_alpha | 32 | 27 | 3 | 2 | 0 |
| path alpha->beta | 8 | 8 | 0 | 0 | 0 |
| path alpha->gamma | 8 | 7 | 0 | 1 | 0 |

Each record also keeps the census by the older product definition, the class from the
iodine sublattice's a-CNA fractions at first conversion and at 1 ns (`census_acna`,
labelled as such, not the paper's product). Every per-arm row equals
`tests/fixtures/agi_es380_products_44.csv`, column for column.

## Analysing a run of your own

`bash experiments/es_agi/run/10_analyze_run.sh DIR` reads one run folder of
`run/07_md.sh` (its `traj.lammpstrj` and `COLVAR`; `--dump` / `--colvar` name other
files) and applies the census's own rule to it: `analysis/one_run.py` calls the
functions of `analysis/census.py` that measured the 44 GNN runs, with the thresholds of
`system.yaml`. It prints the length analysed (the last a-CNA sample), the first
conversion, the largest `metad.bias` up to the first conversion, in units of $k_BT$
(the census's `bias_kT`), the stacking of the five
frames 5 to 50 ps after the first conversion and the product (sd, $\beta$ or $\gamma$);
`--out JSON` also writes the record. On the folders of `halpha_s1`, `halpha_s2`,
`halpha_s20` and `path_hcp_s8` it gives exactly their rows of `expected/agi_es380.json`
(`tests/es/test_es_agi_one_run.py`). Three cases the rule cannot decide are said in words
instead:

* a run that never converts is "none within T ps", T the length analysed: a longer run
  may still convert;
* a run that ends less than 50 ps (plus the 1 ps margin) after its first conversion has
  no complete product window: the product is "undetermined (window incomplete)", and
  the output lists the window's five times and the frames the dump holds;
* a converted run whose stacking has no repeat unit, or two units tied for the most
  frequent, is "undetermined", with the reason.

A dump whose last frame is torn (the engine still writing, or a killed job) is read up
to its last whole frame, and a `COLVAR` up to its last whole line; the output says so.

**A demo from a clone.** `data/tiny/es_agi_demo_run/` holds 145 ps of the archived
`halpha_s2`, thinned to one frame per ps, positions only;
`run/10_analyze_run.sh` on it, with `--plot experiments/es_agi/_reproduce/diagnosis_halpha_s2.png`
(a git-ignored folder) and the released joint checkpoint as `--checkpoint`, gives the full
run's first conversion, stacking unit and product and draws the page (`data/tiny/es_agi_demo_run/README.md`, `tests/es/test_es_agi_demo_run.py`). It is a
demo of the tool, not a result.

**The diagnosis page.** `bash experiments/es_agi/run/10_analyze_run.sh DIR --plot [OUT]`
also draws one page of the run (`analysis/diagnosis.py` gathers it, `analysis/diagnosis_page.py`
draws it in the palette and blocks of Fig. 4, `figures/common/es_blocks.py`). `OUT` is a `.png`
or `.pdf`, or a folder; a bare `--plot` writes `diagnosis_<run>.png` in the current folder.
The header is the verdict above, in the record's words. Then:

* **a**, the run's 20 ps mean in the plane of the COLVAR's `s_alpha` and `s_hcp` (the
  $h_\alpha$, $h_\beta$ axes of Fig. 4), coloured by time, with the basin anchors Fig. 4 marks
  (`configs/path_recalibration_380.json`) and, for a path deck, the path and its walls;
* **b**, the biased CV (the deck's `METAD ARG`; "unknown" when `DIR` holds no deck) against the
  potential energy per atom of the last thermo section of `lmp.log`, each thermo row beside the
  `COLVAR` row of its time, with the basins of that CV as bands; on a path deck only the two
  phases the path joins are drawn (the third basin lies outside the walls);
* **c**, the run's first conversion among the paper's runs of its CV (`expected/agi_es380.json`);
  the paper's run of the same name is one of them, drawn as an open ring and said so;
* **d**, against time: the biased CV with the basins; the bias in $k_BT$ and the largest bias up
  to the first conversion; the mean probability of each of the 14 microstates over the Ag atoms
  (the joint checkpoint of `configs/export.yaml`, linked by `run/01_fetch.sh`, or
  `--checkpoint CKPT`; on a biased run these follow the bias, so they are not an independent
  phase identification); the iodine a-CNA fractions of the census's 5 ps samples, the samples
  the first conversion is read from; the Ag–Ag $g(r)$ first peak and its ordered cut; the share
  of anti-site Ag (another Ag within 3.4 Å, ported from the research diagnosis page), with the
  levels of the three unbiased 380 K runs (`expected/ag_site_reference.json`, written by
  `analysis/ag_reference.py`); each sample's a-CNA class (`census.py` `classify`, the older
  definition, not the product) and Ag order;
* **e**, the iodine at the run's events (the start, the first conversion, the five window
  frames, the end), coloured by a-CNA class and seen as Fig. 4 shows it, along a close-packed
  row with the stacking axis up (the cameras of `experiments/es_agi/analysis/cameras.py`), with each
  window frame's own stacking unit (none under an $\alpha$ frame of a run that never converts).

The page needs the dump and the `COLVAR` (as the record does); `lmp.log` for **b**, the
`s_alpha` and `s_hcp` columns for **a**, the PLUMED deck in `DIR` for the biased CV and its
path, a run named in `system.yaml`'s `es.arms` for **c**, and the checkpoint and torch for the
microstates. A panel whose input is missing says so in its place; a `COLVAR` longer than the
dump is drawn to the dump's end, with a note. On one CPU node, `--plot` takes a 1 ns run
20 s to 39 s.

Its events are the census's: the first conversion and the five window frames.

What the tests hold (`tests/es/test_es_agi_ag_sites.py`, `tests/es/test_es_agi_one_run.py`): the Ag
read on constructed zincblende and rocksalt cells; on `halpha_s2` the page's anti-site,
tetrahedral and octahedral samples at 0, 100, 500 and 1000 ps equal the research diagnosis
record's, and its a-CNA rows give back the committed census row; the reference levels
regenerate from the unbiased runs and equal the research record's to the last digit.

## The steps and the analysis tools

`md/es/agi/code/biased/` holds the paper's batch launcher and engine input, transcribed
(`md/es/agi/code/biased/env_notes.md`); `run/07_md.sh` is the launch step, one run per call, with no
queue. The README's "Steps" table is the short form of this one. Each step is `bash experiments/es_agi/run/<step>`,
from the repository root.

| step | action | input | output |
| --- | --- | --- | --- |
| `run/reproduce.sh` | the steps of a route, after a preflight (`--help`) | what its steps need | what its route's steps write (below) |
| `run/01_fetch.sh` | verifies the released files, links the two run folders; with a data root, checks it holds the joint dataset | `data/released/` | `checkpoints/agi_es/` links; without a data root, the start configuration's `md/` link |
| `run/02_train.sh` | trains `configs/joint_cv.yaml` on the archived dataset; `ENTROVAMP_SMOKE=1`: 2 epochs of 10 batches | the joint dataset under the data root | `checkpoints/agi_es/` (smoke: `checkpoints/agi_es/_smoke/`) |
| `run/03_export.sh` | the three CVs and the export manifest | the run folder, the joint dataset | `_export/` |
| `run/04_deck.sh` | the three decks, from the recorded anchors | `configs/deck_*.yaml` | `_deck/` |
| `run/07_md.sh <family>_s<N>` | one biased run with this repository's deck and CV files; `--dry-run` stages and records only | `_deck/`, the CV files, the start configuration, the engine, the potential | `$RUNS_OUT/es380_agi_<arm>/` |
| `run/08_mliap_latent.sh` | the latent campaign's in-model ML-IAP file (engine's Python) and its three decks | the potential, the latent head's run folder, `configs/mliap_latent.yaml`, `export_latent.yaml` | `_mliap_latent/` (or `MLIAP_OUT`), `_deck_latent/` |
| `run/09_md_latent.sh <family>_s<N>` | one latent-campaign run, the bias inside the pair style; `--dry-run` stages and records only | `_mliap_latent/`, `_deck_latent/`, the start configuration, the engine, the potential | `$RUNS_OUT/esml380mlp64_agi_<arm>/` |
| `run/10_analyze_run.sh DIR` | first conversion, stacking and product of ONE run folder, by the census's own rule (the reference page's "Analysing a run of your own") | `DIR`'s dump, `COLVAR` and `launch.json`; `system.yaml`; `configs/census.yaml` | `--out` record, `--plot` page |

Paths with no top-level folder are under `experiments/es_agi/`; `_*/` folders are
git-ignored. No step writes into `$ENTROVAMP_DATA`.

Notes on the steps:

* `run/02_train.sh`: the config maps the source's `model.{encoder, dim, num_heads,
  n_layers, num_rbf, max_radius}` onto the package's `encoder_type` and `get` block, its
  `train.{lr, max_epochs}` onto `training.{learning_rate, num_epochs}` and its per-block
  `data.{batch_size, num_workers}` onto `training.{batch_size, num_workers}` (a combined
  batch holds 3 x 16 pairs); the package's CE defaults are both
  endpoints and 1e-8. Work: 85001 frames per block x (512, 512, 432)
  atoms, about 4248 optimizer steps per epoch.
* `run/04_deck.sh`, the path decks' rules: ceilings N = -log(eps); `s_path` COMBINE
  COEFFICIENTS u/N (u the unit chord in the plane normalised by N), PARAMETERS the alpha
  anchor (6 decimals); `s_perp` COEFFICIENTS n/N (u rotated by +90 degrees); SIGMA =
  sqrt((c_x sd_x)^2 + (c_y sd_y)^2) / 3 of the alpha basin (7 decimals); KAPPA =
  k_B T / (overshoot x half_width)^2 rounded to 5 eV (`path_hcp` 511.654 to 510.0,
  `path_cubic` 270.627 to 270.0); the research recalibration
  (`mh1_agi_path_recalibration.py` lines 66-67, `TUBE`) carried the half-width from the
  archived S2EM decks. The latent path decks' computed values: `path_hcp` COEFFICIENTS
  0.161653,-0.072494, PARAMETERS 0.406303,7.026294, SIGMA 0.0025693, chord 0.9005, grid
  [-0.2300, 1.2000] x 1700; `path_cubic` 0.174236,-0.102736, 0.406303,3.901627, SIGMA
  0.0014925, chord 0.8987, grid [-0.2700, 1.1450] x 2900.
* `run/07_md.sh` against the research bundle `pbs_mh1_es_agi_bundle.pbs`, whose engine
  line is `CUDA_VISIBLE_DEVICES=$i $MH1LMP -k on g 1 -sf kk -pk kokkos newton on neigh
  half -in "$DECK" -var seed "$seed" -var plumedfile "$plname" -var TK "$TK" -var
  startfile "$STARTFILE"`: the engine options and `-var seed` / `plumedfile` / `TK` (380)
  / `startfile` are the same; different are `-in es_agi.in` (the staged copy),
  `-var model <ENTROVAMP_POTENTIAL>` (the input's model default is `MUST_BE_SET`; the
  research input defaulted to the campaign's file by path), `-var nthermo / nsteps /
  dumpstride`, no `CUDA_VISIBLE_DEVICES` (the bundle put four runs on four GPUs, ran them
  in the background and always exited 0), and two CV files staged, the two the deck
  loads (the bundle copied all three). The run folder may not be a link or hold
  anything; a dry run's folder is populated, so a real launch needs another `RUNS_OUT`
  or arm. Not protected unless its variable is set: the rest of a source tree an input
  was linked from. The engine's Python: `docs/env_es.md`, "The engine's Python".
* `run/09_md_latent.sh` against the latent bundle, whose engine line is `... -in "$DECK"
  -var seed "$seed" -var TK "$TK" -var startfile "$STARTFILE" -var model "$MODEL" -var
  biasmodel "$BIASMODEL"` with `MLES_DECK=plumed.dat`, `MLES_DT_PS=0.001` and the
  research repository on `PYTHONPATH`: here `-in es_agi_latent.in`, `-var nthermo /
  nsteps / dumpstride` added, `-var biasmodel` the model `run/08_mliap_latent.sh` built,
  `MLES_DECK` the deck under its own name, `src/` in front of `ENV_SETUP`'s
  `PYTHONPATH`. Kept from the bundle: the refusals of `MLES_HILLS_IN`, `MLES_FP_LOG` and
  `MLES_LATENT_PROBE` (restart is not supported), the model's checksum check (against
  its build manifest, whose module checksums must be the checkout's: the bundle's
  `MANIFESTSHA` in another form), `TK` equal to the deck's METAD `TEMP`. Its costs, about
  460 s for 10000 thermalisation steps and about 13 h for 1000000 biased steps on one
  A100, are the paper's runs' `lmp.log` Loop times.

`analysis/census.py -c CONFIG --check-links RUN...` (run by `run/01_fetch.sh`) checks that
the `md/` runs this experiment reads (and those named) are linked. Everything the steps
write goes to `_*/` folders beside the configs (git-ignored), never into
`$ENTROVAMP_DATA`.

## The entry point

`run/reproduce.sh` runs the steps of one route after a preflight (`--help`, `--check`,
`--dry-run`). In the clone, under `data/released/` (SHA-256 in `data/released/manifest.json`),
are the joint checkpoint and its training config, the latent campaign's state head, the
three CV files and the start configuration of the runs. One model gives three CV files
because each is its floored-KL CV towards one reference phase ($\alpha$, cubic, hcp), and
PLUMED's METATOMIC action loads one file for one scalar. Not released: the MD runs and
the joint dataset. The default route launches one run of
`--arm`; `--route latent` launches one run with the in-model latent CV
(`run/08_mliap_latent.sh` builds its file and decks), and its run folder is
`esml380mlp64_agi_<arm>/`; `--route demo` draws the
page of the bundled demo run, `diagnosis_halpha_s2.png` (about 30 s), and `--run-dir D`
draws that of a run folder `D` of your own. `--arm` takes `<family>_s<N>` with `halpha`,
`path_hcp` or `path_cubic`; `--from`/`--to` take a step number or name. The engine is not bitwise
reproducible (single precision on the GPU), so a new run reproduces the paper's runs statistically, not byte for byte.

The default route writes the run folder `experiments/es_agi/_runs/es380_agi_<arm>/`
(`RUNS_OUT` names another) and, in `experiments/es_agi/_reproduce/`, the record
`one_run_<run folder>.json` and the page `diagnosis_<arm>.png`; `--dry-run` prints the
commands. Its cost: seconds for the fetch and the deck; the launch, about 8 min of
thermalisation and 15 h for $10^6$ biased steps on one A100; the analysis under a minute.
A new run is one sample of the 20 runs biased along $h_\alpha$ (arms `halpha_s<N>`): set
its first conversion and product beside theirs in `expected/agi_es380.json` (first
conversions from 45 to 880 ps; 18 of 20 stacking-disordered, `products_by_cv.h_alpha`).

## From a clone

The released set is in the repository (`data/released/`, the data root's layout), so a
clone is enough to start: with `ENTROVAMP_DATA` unset and no `md/` map, each step takes
`data/released/` as its data root. Each command below, from the repository root, is run
in a copy of the tracked files by `tests/es/test_es_from_a_clone.py`, which holds each
verdict:

| command | from a clone |
| --- | --- |
| `bash experiments/es_agi/run/01_fetch.sh` | **runs**: checks the seven released files against `data/released/manifest.json` (size and SHA-256), links `checkpoints/agi_es/agi_joint_kag14_mh1_380/` and `checkpoints/agi_es/kag14_380_mlp64_s42/` to them, links the launch's start configuration (the `start_data` companion of `alpha_380K_npt`) in `md/es/agi/results/` to the released `final2.data`, and says so in one line |
| `ENTROVAMP_SMOKE=1 bash experiments/es_agi/run/02_train.sh` | **refuses**: one line: the joint dataset is not released; build one from MD runs of your own |
| `bash experiments/es_agi/run/03_export.sh` | **refuses**: one line: the export measures $q_{\rm ref}$ and the basin anchors on the joint dataset, which is not released; the CV files it would lead to are released |
| `bash experiments/es_agi/run/04_deck.sh` | **runs**: writes the three decks into `_deck/` from the recorded anchors and says in one line that they are not compared with the paper's, whose runs are not released |
| `bash experiments/es_agi/run/07_md.sh halpha_s1 --dry-run` | **runs** with what a user provides (`ENTROVAMP_LMP`, `ENTROVAMP_POTENTIAL`, `RUNS_OUT`, the engine's Python): stages the run folder from `_deck/`, the released CV files and the released start configuration; with an engine file and a potential file alone it refuses for exactly two things, the engine's Python and the potential's SHA-256 |
| `bash experiments/es_agi/run/08_mliap_latent.sh` | **refuses**: one line: `ENTROVAMP_POTENTIAL` is not set; with it, the engine's Python (it needs mace-torch); `run/09_md_latent.sh` needs what `08` builds |

So from a clone a launch takes the released CV files by itself: with no data root,
`run/07_md.sh` checks its output folder against `data/released/`, takes the released CV
files when `CV_DIR` is unset, and reads the start configuration through the `md/` link
`run/01_fetch.sh` made (not made when `md/` already has one, `ENTROVAMP_MD` is set or
`md/results_map.yaml` exists). What a user provides is the engine, its Python and the
potential (`docs/env_es.md`). The potential is MACE-MH-1, which this repository never holds:
`MH1_FETCH=1 bash env/build_lammps.sh` downloads it from its authors (ASL licence), checks
its pinned SHA-256 and exports the matpes-r2scan head (`docs/env_es.md`).

## Retraining

The joint model, its two objectives, the partition and what a retraining can and
cannot reproduce are explained in `docs/joint_model.md`. This section is the AgI part.

`configs/joint_cv.yaml` is `agi_joint_kag14_mh1_380.yaml`, key for key, and matches the
released `training_config.yaml` and the checkpoint's `hyper_parameters`. The
config header lists the keys that are spelled differently here. The objective is the
default, `loss.vamp2: per_block`, with the CE on the first frame of each pair
(`loss.ce_endpoints: t`, `loss.ce_eps: 1.0e-30`).

To retrain on a dataset rebuilt from the `md/` runs (they must be linked, `md/README.md`),
from the repository root, with `$JOINT_DIR` a folder of yours outside the repository
(the file is 1.3 GB on disk, compressed; about 1.5 GB of arrays once loaded):

```bash
python md/link_results.py es/agi
python scripts/build_joint_dataset.py \
    --md-run alpha=es/agi/alpha_380K_npt --md-run cubic=es/agi/cubic_380K_npt \
    --md-run hcp=es/agi/hcp_380K_npt --out "$JOINT_DIR/agi_joint.npz"
entrovamp train -c experiments/es_agi/configs/joint_cv.yaml \
    --set data.npz_path="$JOINT_DIR/agi_joint.npz"
```

The rebuilt blocks are bitwise those of the paper's dataset
(`tests/es/test_build_joint_dataset.py`). `bash experiments/es_agi/run/02_train.sh` trains on a joint
dataset under `$ENTROVAMP_DATA` instead.

`early_stop_patience: 10` is not transcribed, because this runner has no early
stopping. **In the paper's run it fired.** val/loss was best at epoch 7 ($-6.8509$),
and the run stopped at epoch 17 (`logs/version_0/metrics.csv`). A full retrain here
runs all 40 epochs and keeps the best by val/loss, which may land later.

A retrain would not step-match the paper's run anyway. This package scores validation on
the whole split, where the fork averaged per batch, so no `val/loss` or `loss-*.ckpt`
name is comparable with `best-epoch007-loss-6.8509`. The states of a phase may also come
out in another order. What a retrained model must keep is the basin separation of the
three CVs, which `docs/joint_model.md` tabulates for the released GNN model. The 2-epoch smoke
(`ENTROVAMP_SMOKE=1`) trains all three ragged blocks, including the 432-atom hcp
block through the z-path, and runs to `best-epoch001-loss-1.5965` (26 s). Its `training_config.yaml` records `ce_endpoints: t` and `ce_eps: 1e-30`,
and its checkpoint's loss block records the [5, 5, 4] partition from `system.yaml`.
Every number here uses the released checkpoint.
