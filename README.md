<h1 align="center">EntroVAMP</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2611.39626"><img alt="arXiv: 2611.39626" src="https://img.shields.io/badge/arXiv-2611.39626-B31B1B?logo=arxiv&logoColor=white"></a>
  <a href="LICENSE"><img alt="Licence: GPL-3.0-or-later" src="https://img.shields.io/badge/licence-GPL--3.0--or--later-blue"></a>
  <a href="pyproject.toml"><img alt="Python 3.12" src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white"></a>
</p>

<p align="center">
  <a href="#install">Install</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#reproduce-the-paper">Reproduce the paper</a> ·
  <a href="#documentation">Documentation</a> ·
  <a href="#citation">Citation</a>
</p>

**Configurational entropy is the main bottleneck in computing free energies.** EntroVAMP learns coarse-grained atomic states from molecular dynamics (MD), with neither a reference lattice nor hand-crafted descriptors, and gives their entropy, $S_{\mathrm{config}}$. The same run gives $S_{\mathrm{vib}}$, and the states drive enhanced sampling.

<p align="center">
  <img src="figures/readme/framework.png" width="820" alt="The EntroVAMP framework: the entropy splits into electronic, vibrational and configurational parts, the last two from molecular dynamics. A graph network with a VAMPNet head learns each atom's state probabilities, which drive enhanced sampling and give the configurational entropy.">
</p>

## Highlights

- **AgI transition entropy to $\alpha$:** 7.04 J/(K mol atoms) from $\beta$, 7.40 from $\gamma$; 7.4 ± 0.5 measured (Fig. 2, Table S8).
- **Li3PS4 transition temperature:** $\gamma \to \beta$ at 595 ± 13 K; 523–573 K measured (Fig. 3, Table S9).
- **Entropy-biased sampling:** stacking-disordered AgI, absent from training but seen in experiment, is the first product in 18 of 20 runs (Fig. 4).
- **Same with frozen MACE-MH-1 features as encoder:** 27 of 32 runs (Extended Data Fig. 2, Tables S6 and S7).

## Install

```bash
git clone https://github.com/AM3GroupHub/EntroVAMP.git && cd EntroVAMP
bash env/setup_env.sh && conda activate ./.venv-entrovamp   # conda env, torch, PLUMED
```

`ENTROVAMP_SKIP_PLUMED=1 bash env/setup_env.sh` skips the PLUMED build, which the quick start does not need; other routes: [docs/install.md](docs/install.md).

## Quick start

After the install, on a CPU:

```bash
bash experiments/quickstart/run/reproduce.sh            # whole workflow, about a minute
bash experiments/es_agi/run/reproduce.sh --route demo   # one biased run's analysis page
entrovamp svib data/tiny/hcp-AgI-400K-slice.dump -T 400 --dt-fs 10 --type-map 1:Ag,2:I --out svib.json  # S_vib straight from a dump
```

The bundled data only show that the code runs. For your own MD, of 1 ns or more: [experiments/quickstart/README.md](experiments/quickstart/README.md).

## Usage

- `entrovamp train`, `encode`, `entropy`: per-atom states, then $S_{\mathrm{config}}$.
- `entrovamp diagnose`: whether the learned states are usable.
- `entrovamp svib`: $S_{\mathrm{vib}}$, classical and quantum, from velocities.
- `entrovamp export-cv`, `deck`: a PLUMED collective variable and metadynamics deck.

## Reproduce the paper

| Paper | Code | Needs |
|---|---|---|
| 25 of 32 figures and tables | [`figures/paper_figures.ipynb`](figures/paper_figures.ipynb) | a clone, a CPU |
| Table S8, AgI values of Fig. 2 | [`entropy_agi`](experiments/entropy_agi/README.md) | your MD, a GPU |
| Li3PS4 $S_{\mathrm{config}}$, one grid point | [`entropy_lps`](experiments/entropy_lps/README.md) | your MD, a GPU |
| Fig. 4, Extended Data Fig. 1, Tables S6–S7 | [`es_agi`](experiments/es_agi/README.md) | MD engine, GPU, 15 h per run |

An experiment runs as `bash experiments/<name>/run/reproduce.sh`; `--check` lists what is missing.

- **Not released:** the MD trajectories, the entropy models and the fine-tuned Li3PS4 potential. Each experiment trains and analyses MD you run (for Li3PS4, one grid point, named in its configs), so new MD reproduces the paper statistically ([docs/data.md](docs/data.md)).
- **Figures:** all 25 are drawn from committed data; no experiment regenerates Fig. 3's free energies, Table S9 or Figs. S15–S16.

## Documentation

| Page | Contents |
|---|---|
| [docs/install.md](docs/install.md) | install routes, the MD engine |
| [docs/reference.md](docs/reference.md) | package and command line |
| [experiments/README.md](experiments/README.md) | one folder per paper result |
| [figures/README.md](figures/README.md) | every figure and table drawn here |
| [docs/data.md](docs/data.md) | data, paths, what is reproducible |
| [md/README.md](md/README.md) | the MD inputs |

## Citation

If you use EntroVAMP, please cite:

```bibtex
@misc{chen2026entrovamp,
  title  = {Linking information entropy to atomistic thermodynamics by dynamically coarse-graining graph latent representations},
  author = {Chen, Mengyi and Wang, Xintian and Zhang, Zihan and Li, Qianxiao and Zhong, Peichen},
  year   = {2026},
  eprint = {2611.39626},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.stat-mech}
}
```

## Licence

The code and the released files are licensed under GPL-3.0-or-later (`LICENSE`); the data, the figures drawn here and the documents made by this project are licensed under CC BY 4.0 (`LICENSES/CC-BY-4.0.txt`). The manuscript's figure files (`figures/reference/`, the figure above) are not licensed here; third-party terms: `THIRD_PARTY.md`; scopes: [docs/licensing.md](docs/licensing.md).
