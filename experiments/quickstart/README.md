# quickstart

The package's whole workflow on a bundled slice of hcp-AgI, on a laptop CPU, as a template
for your own trajectory: `bash experiments/quickstart/run/run_all.sh`. **182 frames (1.8 ps)
cannot give a physical number**; no figure or table of the paper uses it.

## Reproduce

**Prerequisites.** The package environment (`bash env/setup_env.sh`, then
`conda activate ./.venv-entrovamp`); no GPU, no download, no trained model.

```bash
bash experiments/quickstart/run/reproduce.sh --check   # each prerequisite: ok or missing
bash experiments/quickstart/run/reproduce.sh           # run/run_all.sh, from an empty _work/
```

`INPUT_DUMP=<your dump>` replaces the bundled slice; `--from`/`--to` run single steps.
Everything goes to `experiments/quickstart/_work/` (git-ignored), in about a minute.

**Reading the result.**
- No value is checked: step 06 checks only that the files and keys are there and consistent.
- "NOT USABLE" from step 04 is the expected verdict on so short a slice.

## Steps

Input: `data/tiny/hcp-AgI-400K-slice.dump`, 182 frames of 432 atoms, 10 fs apart, with
velocities. Paths are under `experiments/quickstart/`.

| step | action | output |
| --- | --- | --- |
| `run/01_train.sh` | trains a tiny model, `configs/train.yaml` | `_work/run/` (a link to it) |
| `run/02_encode.sh` | the per-atom state probabilities | `_work/run/encode_cache/` |
| `run/03_entropy.sh` | $S_{\rm config}$, `configs/entropy.yaml` | `_work/run/entropy/entropy_Ag.json` |
| `run/04_diagnose.sh` | are the states usable? | `_work/run/diagnose/<figure>_Ag.png`, JSON |
| `run/05_svib.sh` | $S_{\rm vib}$, with `entrovamp svib` | `_work/svib_hcp.json` |
| `run/06_check.sh` | the files against `expected/quickstart.json` | nothing (your dump: `skipped`) |

For your own trajectory, copy the folder and change eleven lines: `docs/experiments/quickstart.md`,
"Your own trajectory" and "Choosing K and the lag, and reading the result".

## Documentation

- [Reference page](../../docs/experiments/quickstart.md): each step, your own trajectory.
- [`experiments/README.md`](../README.md): the experiment layout and the checks of the diagnosis.
- [`checkpoints/README.md`](../../checkpoints/README.md): the run-folder layout.
