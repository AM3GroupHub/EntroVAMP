# entropy_lps: reference

This page holds the detail of `experiments/entropy_lps/` that its README leaves out: the
default route, what the figures add, the campaign, what each grid point uses, the m-scan
radius, and $S_{\rm vib}$ of the nine iso exp-cell chains. How to reproduce is in
`experiments/entropy_lps/README.md`. Paths without a top-level folder are relative to
`experiments/entropy_lps/`.

*The reference* is the authors' own analysis (its trained models, encodings, $S_{\rm config}$
and $S_{\rm vib}$), with which the paper's Li₃PS₄ numbers were made. It is not released; its values enter this
repository only as numbers in `expected/`, with their source named (the `reference` half of
`lps_sconfig.json`, the quantum values of `lps_svib.json`).

## The default route

With `OWN_DATA=1` (the default route of `run/reproduce.sh`) a step reads your data and
writes to `_reproduce/`. The route works at one grid point: `run/02_train.sh`
trains `configs/train_*.yaml`, of which one ships, `train_alpha_Li_300K.yaml` (α, Li,
300 K, K = 4, lag 30 frames, 50 epochs); the
decision window is stated in `configs/entropy_alpha_Li_300K.yaml`: 0.7 of the
$2\times166667$ frames the train config encodes. `run/02_train.sh` records the model in
`_reproduce/runs/alpha_Li_300K.ckpt`, and `run/02_encode.sh` writes the encoded frames'
positions to `_reproduce/traj/alpha_Li_300K.npz`. $S_{\rm config}$ of Li is computed at
$m = 8$, with the sieve (the test that picks $S_{\rm atom}$ or $S_{\rm loc}$) off for Li
(`system.yaml`), and the diagnosis runs the lag scan, the spectral gap and the confidence
check. $S_{\rm vib}$ is printed beside the value pinned for the α 300 K chain in
`expected/lps_svib.json`, with the difference. $S_{\rm vib}$ follows the reference
recipe: 2048-frame segments, trapezoid, a 1e-12 eV floor; it uses all the frames of your
run, and has configs only for the nine chains at 300, 600 and 1000 K.
`tests/test_reproduce.py` holds the route's dry run and how its $S_{\rm vib}$ step names
your files.

The default route needs the package environment, a CUDA GPU and your own α-Li₃PS₄ run at
300 K under `$ENTROVAMP_DATA/Data/LPS_ISOEXP/`, with the file names of
`configs/train_alpha_Li_300K.yaml`. It writes
`entropy_alpha_Li_300K.json`, `diagnose/` and `svib_alpha_Li_300K.json` to
`experiments/entropy_lps/_reproduce/`, nothing committed. `TRAIN_SET`, ..., `SVIB_SET` add
overrides; `--dry-run` prints the commands; `--from`/`--to` take a step number or name. Its
cost: one GPU training job; minutes for encoding, $S_{\rm config}$ and the diagnosis; about
10 min and under 1 GB for $S_{\rm vib}$. Setting your $S_{\rm config}$ beside point
`alpha/Li/300` (K = 4) of `expected/lps_sconfig.json` is a statistical comparison. Another
grid point: copy `configs/train_alpha_Li_300K.yaml` and `configs/entropy_alpha_Li_300K.yaml`
under its name, with the point's K (`expected/lps_sconfig.json`, `reference.points`).
$S_{\rm vib}$ has configs only at 300, 600 and 1000 K (`configs/svib_<phase>_<T>K.yaml`);
another temperature needs one of your own.

## Additions in the figures

The paper's Li₃PS₄ figures draw the committed arrays of `figures/fig3_lps/figdata/` (`docs/figures.md`),
which add what is not recomputed here: the runs at 312.5–387.5 K, the α runs of four more
velocity seeds that the paper averages at 300–400 K, $S_{\rm vib}$ at the reference
temperature $T_0 = 350$ K, and the free energies, thermodynamic integration and transition
temperatures of Fig. 3 (`fig:lps_stability`), Table S9 (`tab:si_lps_ref`) and Fig. S16
(`fig:si_lps_directsum`). At 115 of the 126 grid points the $S_{\rm config}$ the paper draws
in Fig. S11 (`fig:si_lps_sconfig`) is the reference table's, which this package's
recomputation agrees with, and so are the numbers of states of Fig. S6
(`fig:si_lps_nstates`) and their K rule, where it was run. This experiment computes
$S_{\rm config}$ per atom of the cell; P has one state, so its $S_{\rm config}$ is 0. The
63 MD runs of the grid are the main grid of `docs/md.md` (MD velocity seed 42); the 75
chains of the campaign reach 1000 K.

On all 126 points the package's `S_loc(m = 8)` (`ours` in `expected/lps_sconfig.json`, full
precision) rounds to the reference printed 3-decimal value, the largest difference 5.0e-4;
the 63 per-atom totals agree with the reference 4-decimal ones within 4.1e-4.

## The campaign

The iso exp-cell runs: α, β and γ Li₃PS₄, NPT at
1 bar with the cell shape held at the experimental a:b:c, MACE fine-tuned to
r2SCAN+rVV10, 300-800 K every 25 K plus 850, 900, 950 and 1000 K, 5 ns per chain in
four chunk files, 6 fs between saved frames. The MD is the 75 runs of
`md/li3ps4/results/manifest.yaml` (`md/li3ps4/README.md` has the protocol). The MD
extends to 1000 K and `S_vib` (below) uses those chains; `S_config` is evaluated up to
800 K, as in the paper: 63 chains. One per-site model per (phase, element, temperature):
Li and S, 126 models; P has one state (K = 1), so `S_config(P) = 0` and it has no model.

| file | item |
| --- | --- |
| `system.yaml` | what every point shares: 6 fs, the type map, m = 8, the Li sieve setting, both windows, the own-motion check for S and P |
| `expected/lps_sconfig.json` | the reference `S_loc(m = 8)` and `S_config` per atom (the `reference` half), and this package's full-precision values (`ours`) |
| `expected/lps_svib.json` | the reference quantum $S_{\rm vib}$ of the nine chains and the classical values this package computes |

## Settings per point

* **K**: the smallest K that passed the usability check, as in the paper (the reference
  values the paper's free-energy curves use). Li K switches in the reference table: β 2 → 3 at 375 K and 3 → 4 at 500 K, γ 2 → 4
  at 800 K; α is 4 throughout. S: α 2, β 3, γ 3.
* **One K that the reference table does not carry:** γ Li 775 K uses K = 4 (the reference
  table has 2), the largest trained K that passes the lag scan and the spectral gap
  (`reference.overrides` of `expected/lps_sconfig.json`). The point's reference
  `S_loc(m = 8)` is the reference calculation of that model, and the chain's per-atom total
  is computed from the reference printed values.
* **The package's K rule is different.** `states.transition.select_K` takes the LARGEST
  trained K that is not over-split over the lag scan (λ_K below -0.02 at a lag up to
  10 ps) and shows no spectral gap (no ratio of consecutive implied timescales above
  `gap_max`, 200); it can only be applied where a model with more states exists and has
  been encoded. With the spectral-gap test beside the sign rule (the package's default),
  it returns the reference K at every Li point where it was applied.
* **Which model**: seed 42, the gate passed, and for Li the reference sieve-off
  calculation; at `alpha_S_325K_K2` the reference table's value is a warm-started seed-44
  model, and that is the one used.
* **m = 8** for Li and S (`system.yaml`, `first_shell_cn`), the neighbour count of the
  reference table, given to the estimator (the report's `m_source` is `spec`); S_loc over
  the fixed m grid is in every report beside it as information (`m_scan`).
* **Sieve**: Li at `sieve_thresh: 0`, `sieve_floor_J: 0` (the reference sieve-off calculation:
  `S_loc` at every temperature, no jump between estimators); S at the paper's 0.003 and
  0.01 J/(K mol).
* **Windows**: the decision window is the models' training split, 0.28 of the rows
  encoded (233333 frames, the first 1.4 ns); the report window drops the first 100000
  rows (600 ps).
* **α 300 K** is encoded from 1.5 ns on (the reference cut file `traj_t2` + c3 + c4, from step
  1500000 inclusive: 583334 rows), because the chain is not stationary before about
  1.15 ns. Its decision window is 0.28 × 583334 = 163333 frames (1.5-2.48 ns) and its
  report window 2.1-5.0 ns.

## The m-scan radius

* **The m-scan reaches past the exact minimum-image radius.** The scan's largest shell
  (m = 48) reaches 7.9 to 9.5 Å, the exact minimum-image radius of the cell (half its
  smallest width, over the report window) is 7.7 to 8.6 Å, and in 97 of the 126
  reports the first is the larger. Past that radius neighbour ranking is
  not guaranteed to be the nearest image. The quoted m = 8 shell is well inside it; only
  the large-m rows of the `m_scan` information table are affected. Every such report
  carries the warning (`r_scan_max`, `r_mic_exact` in its JSON).


## The S_vib recipes of Li₃PS₄ and AgI

**AgI uses a different $S_{\rm vib}$ recipe, on purpose**: one Hann window over the whole
analysis window, the exact piecewise-linear integral (`quadrature: exact`), and no floor
(`low_e_cut_eV: 0`); see `docs/experiments/entropy_agi.md`, "The S_vib recipes of AgI and
Li₃PS₄". Li₃PS₄ keeps the reference recipe, non-overlapping 2048-frame Hann segments and the
trapezoid with a 1e-12 eV floor, because the paper's Li₃PS₄ free-energy curves are built on
the reference $S_{\rm vib}$ values, and that recipe reproduces them: the nine chains match
the stored values to better than 1e-6 J/(K mol), the tolerance of the trajectory-backed test.

## S_vib of the iso exp-cell chains

The paper's Li₃PS₄ free energies (`fig:lps_stability`, `tab:si_lps_ref` and
`fig:si_lps_directsum`) take `S_vib`
from a different run set than the table above: the iso exp-cell chains
(MACE fine-tuned to r2SCAN+rVV10 (`R2_S10_150`), NPT iso with the experimental a:b:c,
5 ns per chain in four dump chunks), analysed by the reference S_vib recipe. The paper prints the classical $S_{\rm vib}$ of the three polymorphs at
$T_0 = 350$ K in the reference table (`tab:si_lps_ref`), a temperature these nine
configs do not cover; the figures draw it from the committed arrays of `figures/fig3_lps/figdata/`.

Nine configs, `configs/svib_<phase>_<T>K.yaml` for α, β, γ at 300, 600 and 1000 K,
carry the reference S_vib recipe and compute it with this package. Each names its MD run, `md_run:
li3ps4/<phase>_<T>K`, and `md/li3ps4/results/manifest.yaml` supplies the four chunk
files in order, 6 fs between frames, the temperature, the type map and the reference
equilibration start `t_eq_ps` (0 for six chains; 1500 ps for α 300 K, 500 ps for β
1000 K, 350 ps for γ 1000 K): the frames with time strictly greater than `t_eq_ps`
are used, `skip_frames = floor(1000 t_eq_ps / 6) + 1`. The recipe itself, in every
config: mass-weighted spectrum with the centre of mass removed frame by frame,
Hann-windowed non-overlapping **2048-frame segments** (the remainder dropped; the
segments' power averaged, then normalised once), the
**trapezoid** with a **1e-12 eV** floor, masses Li 6.941 / P 30.974 / S 32.065 (the
reference `MASS`). The reference stores the quantum value; the configs' headline is classical, and every
`svib` report carries both. Expected values: `expected/lps_svib.json` (the reference quantum
values and frame counts, from the reference `iso_summary.csv`, and the classical values this
package computes from the same spectrum).

**The AgI recipe on these chains.** The two recipes give
nearly the same values here. On these nine chains (classical, J/(K mol), AgI recipe minus
the reference recipe): at 300 K −0.012 (γ), −0.001
(β), −0.004 (α), against noise of about 0.01 to 0.02. The floor alone accounts for
0.001 or less at 300 K. At 1000 K the AgI recipe is lower by 0.03 to 0.11, mostly from
the floor. This comparison is not part of the test suite.

Running one chain (link the chunks first, `md/README.md`):

```sh
python md/link_results.py                       # once per machine
entrovamp svib -c experiments/entropy_lps/configs/svib_gamma_300K.yaml \
    --set out=/tmp/svib_gamma_300K.json        # streamed: ~10 min, < 1 GB
```

The nine chains through `entrovamp svib -c configs/svib_<run>.yaml`, on a shared 16-core
node, three at a time, streamed (J/(K mol of atoms);
"reference" is the reference `iso_summary.csv`; the classical column is pinned in
`expected/lps_svib.json`):

| phase | T (K) | t_eq (ps) | frames used | segments | quantum, ours | quantum, reference | ours − reference | classical, ours | wall | peak RSS |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| α | 300 | 1500 | 583333 | 284 | 25.535266154113 | 25.535266154613 | −5.0e-10 | 23.321831153161 | 9:03 | 0.55 GB |
| α | 600 | 0 | 833333 | 406 | 42.558429170417 | 42.558429171231 | −8.1e-10 | 41.978098344590 | 10:26 | 0.55 GB |
| α | 1000 | 0 | 833333 | 406 | 57.059502685423 | 57.059502686601 | −1.2e-09 | 56.856840264310 | 11:34 | 0.55 GB |
| β | 300 | 0 | 833333 | 406 | 25.128985757358 | 25.128985757746 | −3.9e-10 | 22.894547243561 | 9:36 | 0.55 GB |
| β | 600 | 0 | 833333 | 406 | 42.198352678516 | 42.198352679296 | −7.8e-10 | 41.614385997445 | 10:39 | 0.56 GB |
| β | 1000 | 500 | 750000 | 366 | 56.826919364905 | 56.826919366067 | −1.2e-09 | 56.623053711819 | 11:09 | 0.56 GB |
| γ | 300 | 0 | 833333 | 406 | 23.755603913536 | 23.755603913992 | −4.6e-10 | 21.413062599079 | 9:23 | 0.55 GB |
| γ | 600 | 0 | 833333 | 406 | 40.583651307911 | 40.583651308651 | −7.4e-10 | 39.973595611744 | 9:22 | 0.62 GB |
| γ | 1000 | 350 | 775000 | 378 | 58.265371127197 | 58.265371128415 | −1.2e-09 | 58.068120380986 | 9:30 | 0.55 GB |

Every quantum value is 1.5e-11 to 2.1e-11 RELATIVE below the reference values: about what
`constants.R_GAS` accounts for (the exact SI value truncated to ten digits, 1.8e-11
relative), the rest at the level of floating-point summation, not a difference in
the spectrum. Frame counts and segment counts equal the reference counts exactly; no
frame was dropped at a chunk join.

What is **verified** (`tests/experiments/test_experiment_entropy_lps.py`):

* From the dumps, all nine chains (`test_the_nine_svib_configs_reproduce_the_reference_values_from_the_dumps`,
  marked `slow`; about ten minutes each, so run them on purpose:
  `pytest -m slow tests/experiments/test_experiment_entropy_lps.py`; the quick suite,
  `pytest -m "not slow"`, leaves them out). Each config through `run_svib`, as
  `entrovamp svib -c` runs it, must give the reference quantum `S_vib`
  within 1e-6 J/(K mol), the reference `n_frames_used` exactly and `floor(n_frames_used / 2048)` segments.
  They need the chunks linked under `md/li3ps4/results/`; a registered skip otherwise.
* On a bare clone: the nine configs state the reference S_vib recipe and name their `md/`
  run; each run's `t_eq_ps` gives the reference `n_frames_used` through the identity above;
  `expected/lps_svib.json` is internally consistent.
* On a bare clone, the integral on a **synthetic** spectrum the test builds on the
  reference energy grid (the rFFT axis of a 2048-frame segment at 6 fs: 1025 points 0.3366 meV
  apart): a Debye-like E² part plus three Gaussian bands up to 55 meV, once with
  g(0) = 0 and once with a small finite g(0). `entrovamp.thermo.s_vib` with the
  configs' cut and quadrature equals an independent transcription of the reference formula (E
  clipped at 1e-12 eV, the trapezoid, 3R after normalising the area to 1) to 1e-10
  relative for both kinds, and quantum > classical.

The reference spectra and stored values are not distributed with this repository;
the reference numbers
enter it only as the values in `expected/lps_svib.json`, with their source named.

What is **not verified** here: the other 66 temperatures of the campaign (the
manifest has 75 chains; nine are configured), and the spectrum itself beyond the
integrals of it (the saved reference spectra are compared only at 300 K, through their
integrals).
