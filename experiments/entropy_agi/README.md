# entropy_agi

The configurational and vibrational entropy of the $\alpha$, $\beta$ and $\gamma$ phases of AgI
at 400 K, and the two transition entropies. It stands behind Table S8 and the AgI values of
Figs. 2 and S10. **The MD and the trained models are not released.**

## Reproduce

**Prerequisites.**
- The package environment and a CUDA GPU.
- Your own three 400 K NVT runs, as `$ENTROVAMP_DATA/Data/AgI/{alpha,cubic,hcp}-AgI-NVT-400K.dump`
  (the paper's MD: `md/agi/README.md`).

```bash
bash experiments/entropy_agi/run/reproduce.sh --check   # bare clone: data root and GPU missing
bash experiments/entropy_agi/run/reproduce.sh           # per phase: train, encode, S_config, ...
```

It writes the models to `checkpoints/agi/<run>/` and the reports to
`experiments/entropy_agi/_reproduce/`. Training takes 1.5 to 1.8 h per phase on one A100.

**Reading the result.**
- A new model numbers its states differently: compare $S_{\rm config}$ and the diagnosis.
- Your $S_{\rm config}$ is per mole of AgI, Table S8 per mole of atoms: halve it
  (`docs/experiments/entropy_agi.md`, "Per-atom versus per-AgI").

## Steps

| step | action | output |
| --- | --- | --- |
| `run/02_train.sh` | one model of per-atom states per phase | `checkpoints/agi/<run>/` |
| `run/02_encode.sh` | the state probabilities of every frame | `<run>/encode_cache/` |
| `run/03_analyze.sh` | $S_{\rm config}$ per phase | `_reproduce/` |
| `run/04_diagnose.sh` | are the states usable? | `_reproduce/diagnose/` |
| `run/04_svib.sh` | $S_{\rm vib}$ per phase from the velocities | `_reproduce/` |

$S_{\rm vib}$ follows the paper's recipe (`docs/experiments/entropy_agi.md`, "The S_vib
recipes of AgI and Li₃PS₄").

### Retraining

Retrained from scratch at seed 42, the models give 9.916, 1.000 and 0.720 J/(K mol AgI) for
$\alpha$, $\gamma$ and $\beta$, against the published 9.916, 1.000 and 0.712. Compare your own
$S_{\rm config}$ within 7 % of the published value, once `entrovamp diagnose` finds the states
usable.

## Documentation

- [Reference page](../../docs/experiments/entropy_agi.md): inputs, outputs, retraining.
- [`md/agi/README.md`](../../md/agi/README.md): the MD.
