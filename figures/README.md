# figures/

Every figure and table this repository draws, 25 of the manuscript's 32, each a folder with its data (`figdata/`) and `draw.py`. A clone is all they need: no data, no model, no download.

## Usage

```bash
pip install -e ".[figures]" jupyterlab
jupyter nbconvert --to notebook --execute --inplace figures/paper_figures.ipynb  # all, about a minute
python figures/fig3_lps/draw.py                                                 # one, into figures/out/fig3_lps/
```

`figures/paper_figures.ipynb` is committed executed: open it to see every page.

## Figures

| Paper | Content | Folder |
|---|---|---|
| Fig. 2 | Three-well potential states; AgI entropy | `fig2_toy_agi` |
| Fig. 3 | Li3PS4 entropy and phase stability | `fig3_lps` |
| Fig. 4 | AgI enhanced sampling at 380 K | `fig4_agi_es` |
| Extended Data Fig. 1 | Stacking-disordered AgI sequences | `ed1_sd_gallery` |
| Extended Data Fig. 2 | AgI enhanced sampling, MACE-MH-1 encoder | `ed2_agi_es_latent` |
| Fig. S1 | AgI mean squared displacement | `si/agi_msd` |
| Figs. S2–S3 | Li3PS4, potential vs DFT / MD runs | `si/lps_potential`, `si/lps_md` |
| Fig. S4 | Alanine dipeptide states | `si/alanine` |
| Figs. S5–S6 | Number of states, AgI / Li3PS4 | `si/agi_ksel`, `si/lps_nstates` |
| Fig. S7 | Lag scan of $\gamma$-Li3PS4 | `si/lps_lagscan_gamma` |
| Fig. S8 | Lag scan of $\beta$-Li3PS4 | `si/lps_lagscan_beta` |
| Fig. S9 | Lag scan of $\alpha$-Li3PS4 | `si/lps_lagscan_alpha` |
| Tables S6–S7 | AgI enhanced sampling, settings / products | `si/tab_es`, `si/tab_es_products` |
| Fig. S10 | Neighbor-count estimator for AgI | `si/agi_hongliu` |
| Table S8 | AgI entropies against experiment | `si/tab_agi_entropy` |
| Fig. S11 | Li3PS4 configurational entropy | `si/lps_sconfig` |
| Fig. S12 | Li local entropy against neighbors | `si/lps_mscan` |
| Fig. S13 | Li states and crystal sites | `si/lps_sitemap` |
| Fig. S14 | Li state lifetimes and spectra | `si/lps_timescales` |
| Table S9 | Li3PS4 reference entropies at 350 K | `si/tab_lps_ref` |
| Fig. S15 | Li3PS4 free energies at other $T_0$ | `si/lps_t0scan` |
| Fig. S16 | Li3PS4 direct sum against the integral | `si/lps_directsum` |

Not drawn: Figs. 1 and 5, schematics; Tables S1 to S5, notation, settings and DFT energies typed in the paper.

## Documentation

- The paper's own file of every figure: `figures/reference/`.
- Fonts: Arial is not shipped; set `ENTROVAMP_FIGURE_FONTS` to a folder holding it, else the pages are drawn in DejaVu Sans with the same numbers.
- Everything else (the folder contract, what each `figdata/` holds, how close each page comes, adding a figure): [docs/figures.md](../docs/figures.md).
