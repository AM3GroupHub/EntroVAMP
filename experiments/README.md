# Experiments

One folder per computation: three stand behind the paper, one is a worked example. The package
holds the method; an experiment holds its system, in `system.yaml` and its configs.
`tests/experiments/test_experiment_contract.py` enforces the rules of [docs/contract.md](../docs/contract.md).

## Reproduce

| Experiment | Paper | Needs |
|---|---|---|
| [`quickstart`](quickstart/README.md) | none: the workflow on a bundled slice; a template | a clone, a CPU, a minute |
| [`entropy_agi`](entropy_agi/README.md) | AgI at 400 K: Table S8, the AgI values of Fig. 2 | your MD, a GPU |
| [`entropy_lps`](entropy_lps/README.md) | Li3PS4, 300 to 800 K: $S_{\rm config}$ behind Fig. 3 | your MD, a GPU |
| [`es_agi`](es_agi/README.md) | AgI at 380 K: Fig. 4, Extended Data Figs. 1, 2, Tables S6, S7 | engine, potential, GPU |

Each runs as `bash experiments/<name>/run/reproduce.sh`: `--check` lists what is missing and
`--dry-run` prints the commands. **The paper's MD runs are not released**; the released
set is in the repository, under `data/released/`. What a reader can reproduce:
[docs/data.md](../docs/data.md).

## Layout

```
experiments/<name>/
  README.md    what it computes: Reproduce, Steps, Documentation
  system.yaml  phases, files, type_map, timestep, first_shell_cn, sieve_frames
  configs/     train_*.yaml, entropy_*.yaml, svib_*.yaml, ...
  run/         02_train.sh 03_analyze.sh ... reproduce.sh
  expected/    the paper's values (JSON) a result is compared with
```

An enhanced-sampling experiment (`es_*`) adds `analysis/`. Each README links the
experiment's reference page, `docs/experiments/<exp>.md`.

## `diagnose`

`run/04_diagnose.sh` runs `entrovamp diagnose`: four decisive checks (`oversplit` and
`spectral_gap`, together the paper's K rule; `confidence`; `own_motion`), with figures
beside its JSON. Every check, key and figure: docs/contract.md, "`diagnose`".

## Figures

Every drawn figure of the paper is a folder of `figures/`
([figures/README.md](../figures/README.md)); an experiment keeps no `figdata/`. **Figure
code may not read a trajectory, a checkpoint, or a data root.** Fig. 1 is a schematic drawn
by hand in Figma (docs/contract.md, "Not reproducible from data").
