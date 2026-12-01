# data/

Two things, both committed: the toy dataset `data/tiny/` and the released set of the enhanced-sampling
experiments, `data/released/`, with its `manifest.json`. Nothing else is kept here.

## Files

| Item | Location | Committed |
| --- | --- | --- |
| the toy dataset for the tests and the quick start | `data/tiny/` | yes |
| the released enhanced-sampling models, CV files and start configuration | `data/released/` | yes, 7 files |
| MD trajectories, per system | `md/<system>/results/` (`md/README.md`) | the manifest only |
| trajectory caches of the Li3PS4 grid | `md/<system>/cache/<md run>/` | no |
| run folders: one model each | `checkpoints/<system>/<run>/` (`checkpoints/README.md`) | no |
| your own trajectories | `$ENTROVAMP_DATA`, outside the clone | no |

## Data

**`data/tiny/`** (9.9 MB) lets `pytest` and the quick starts run on a bare clone, with no GPU and
no download: 1.8 ps of one AgI phase with its encoding (6.8 MB) and a 145 ps cut of one
enhanced-sampling run (3.1 MB). **No number computed from it is scientific**.

**`data/released/`** holds the trained enhanced-sampling models, their CV files and the AgI start
configuration. It is a data root: the experiments read it when
`ENTROVAMP_DATA` is not set. `python scripts/fetch_data.py <experiment>` checks it against the manifest.

**Not released:** the MD trajectories; the joint datasets, the latent feature subset; the models of
the entropy experiments; MACE-MH-1 (`docs/env_es.md`).

## Released files

Under `data/released/`; `manifest.json` there gives each file's size and SHA-256.

| file | contents |
| --- | --- |
| `checkpoints/enhanced_sampling/training/agi_joint_kag14_mh1_380/` | AgI joint model and its `training_config.yaml` |
| `checkpoints/enhanced_sampling/heads/kag14_380_mlp64_s42/head.pt` | state head of the latent CV |
| `checkpoints/enhanced_sampling/cv/agi380/cv_agi_mh1_{alpha,cubic,hcp}.pt` | the three AgI CV files |
| `enhanced_sampling/AgI_380K/unbiased/agi380_alpha_s1/final2.data` | start configuration of every AgI run |

## Licence

The released files are this project's own, apart from the metatomic-torch wrapper and the PyTorch
modules compiled into the three CV files (BSD 3-Clause, `THIRD_PARTY.md`). They are distributed under
the GNU General Public License, version 3 or later, as the code is (`docs/licensing.md`).

## Documentation

- [docs/data.md](../docs/data.md): how the package finds each of these; what a reader can reproduce.
