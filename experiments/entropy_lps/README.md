# entropy_lps

Configurational entropy of Li and S in the $\alpha$, $\beta$ and $\gamma$ phases of Li3PS4: 126 grid
points from 63 runs, 300 to 800 K. The paper's Li3PS4 figures draw committed data, not
regenerated here. **The MD and the models are not released.**

## Reproduce

**Prerequisites.**
- The package environment and a CUDA GPU.
- Your own $\alpha$-Li3PS4 run at 300 K (protocol in `md/li3ps4/`, whose potential is not
  released) under `$ENTROVAMP_DATA/Data/LPS_ISOEXP/`, with the file names of
  `configs/train_alpha_Li_300K.yaml`.

```bash
bash experiments/entropy_lps/run/reproduce.sh --check   # bare clone: data root and GPU missing
bash experiments/entropy_lps/run/reproduce.sh           # train, encode, S_config, diagnosis, S_vib
```

It trains your own model at one grid point, Li in $\alpha$ at 300 K, into
`checkpoints/li3ps4/<run>/`, and writes the reports to `experiments/entropy_lps/_reproduce/`.

**Reading the result.**
- Set your $S_{\rm config}$ beside point `alpha/Li/300` (K = 4) of `expected/lps_sconfig.json`.
- $S_{\rm vib}$ is printed beside the $\alpha$ 300 K value of `expected/lps_svib.json`, not checked.

## Steps

| step | action | output |
| --- | --- | --- |
| `run/02_train.sh` | trains `configs/train_alpha_Li_300K.yaml` | `checkpoints/li3ps4/<run>/` |
| `run/02_encode.sh` | the state probabilities of every frame | `<run>/encode_cache/` |
| `run/03_analyze.sh` | $S_{\rm config}$ | `_reproduce/` |
| `run/04_diagnose.sh` | are the states usable? | `_reproduce/diagnose/` |
| `run/04_svib.sh` | $S_{\rm vib}$ | `_reproduce/` |

$S_{\rm vib}$ keeps the paper's recipe (`docs/experiments/entropy_lps.md`, "The S_vib
recipes of Li₃PS₄ and AgI").

## Documentation

- [Reference page](../../docs/experiments/entropy_lps.md): each point, the recipes.
- [`docs/figures.md`](../../docs/figures.md): the figures.
- [`md/li3ps4/README.md`](../../md/li3ps4/README.md): the MD.
