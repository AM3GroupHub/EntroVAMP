# es_agi

Well-tempered metadynamics of AgI at 380 K biases a learned collective variable, $h_\alpha$;
each run's product is the stacking of its iodine layers. It stands behind Fig. 4,
Extended Data Figs. 1 and 2, and Tables S6 and S7. **The MD runs are not released.**

## Reproduce

**Prerequisites** (`docs/env_es.md`, "For a user: the four steps"):
- the package environment and a CUDA GPU node;
- the MD engine: `bash env/build_lammps.sh`, then `export ENTROVAMP_LMP=<its lmp>`;
- MACE-MH-1, not shipped: `MH1_FETCH=1 bash env/build_lammps.sh`, then
  `export ENTROVAMP_POTENTIAL=<the .pt>`;
- the engine's Python, named with `MLIAPPY_PYTHON` in `ENV_SETUP`.

```bash
bash experiments/es_agi/run/reproduce.sh --check   # what is missing; exit 1 if any
bash experiments/es_agi/run/reproduce.sh           # 01_fetch 04_deck 07_md 10_analyze_run
```

`--arm` names the run (default `halpha_s1`). `--route demo` draws the analysis page of a
bundled run, with no engine and no GPU.

It writes the run folder `_runs/es380_agi_<arm>/` and, in `_reproduce/`, its record and its
analysis page. The launch needs about 15 h of one A100.

**Reading the result.**
- A new run is one sample of the 20 runs biased along $h_\alpha$ (arms `halpha_s<N>`):
  compare it with `expected/agi_es380.json`.
- The demo is a 145 ps cut of one of the paper's runs: it shows the tool, not a result.

## Steps

Each step is `bash experiments/es_agi/run/<step>`; paths are under `experiments/es_agi/`.

| step | action | output |
| --- | --- | --- |
| `01_fetch.sh` | verifies the inputs, links the released models | `checkpoints/agi_es/` |
| `02_train.sh` | trains the joint model (dataset: `scripts/build_joint_dataset.py`) | `checkpoints/agi_es/` |
| `03_export.sh` | the three CV files (needs the joint dataset) | `_export/` |
| `04_deck.sh` | the three PLUMED decks | `_deck/` |
| `07_md.sh <arm>` | one biased run | `$RUNS_OUT/es380_agi_<arm>/` |
| `08_mliap_latent.sh`, `09_md_latent.sh` | latent model; one latent run | `_mliap_latent/`, `$RUNS_OUT/` |
| `10_analyze_run.sh DIR` | first conversion and product of one run | `--out` record, `--plot` page |

## Documentation

- [Reference page](../../docs/experiments/es_agi.md): every step, your own run.
- [`docs/env_es.md`](../../docs/env_es.md): the MD engine, its Python, MACE-MH-1.
- [`md/es/agi/`](../../md/es/agi/): the paper's MD inputs.
