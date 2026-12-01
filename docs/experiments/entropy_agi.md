# entropy_agi: reference

This page holds the detail of `experiments/entropy_agi/` that its README leaves out: the
inputs, the outputs, the $S_{\rm vib}$ recipes of AgI and Li₃PS₄, the runtime, retraining,
the two windows, reading the numbers, the low-occupancy states, and per atom against per
AgI. How to reproduce is in `experiments/entropy_agi/README.md`. Paths without a top-level
folder are relative to `experiments/entropy_agi/`.

## Inputs

| item | location |
| --- | --- |
| your three 400 K trajectories | `$ENTROVAMP_DATA/Data/AgI/{alpha,cubic,hcp}-AgI-NVT-400K.dump` |
| a 182-frame slice for smoke runs | `data/tiny/agi_hcp_400K` (committed) |

The paper's runs are MACE-MH-1 (matpes-r2scan) LAMMPS NVT, 2 ns per phase, 10 fs between
frames, 200001 frames per dump (`md/agi/README.md`); the lag is 30 frames = 300 fs. `K_Ag`
is 5 for α and cubic, 4 for hcp; `K_I = 1` by construction, so iodine contributes exactly
zero configurational entropy. The trajectories and the trained models are not released.

The AgI entropy table (SI Table S8, `tab:agi_entropy`) is drawn by
`figures/si/tab_agi_entropy/draw.py` from its committed figure data; Fig. 2
(panels f, g) and Fig. S10 read `expected/agi_entropy.json`.

## Commands

**$S_{\rm vib}$** is computed by `run/04_svib.sh` from the dumps alone (no model), one
`configs/svib_<phase>.yaml` per phase. The recipe is the paper's (SI Table S5): frames
60000..200000 of each dump (0.6 to 2.0 ns), the mass-weighted velocity power spectrum with
the centre of mass removed, ONE Hann window over those 140001 frames, and the **classical**
harmonic entropy at 400 K integrated **exactly** between the frequency points
(`quadrature: exact`: `g` linear on each panel, the `ln E` term in closed form) from
`E = 0`, with `low_e_cut_eV: 0`. On the paper's runs that gives 69.482 / 67.041 / 66.542
J/(K mol of atoms) for α / hcp / cubic, about a minute per phase.

**The Hong–Liu comparison is committed data, not computed here** (SI section
`si:agi_entropy` and the right half of `tab:agi_entropy`). Its values are the
neighbour-count $S_\mathrm{config}$ of Q.-J. Hong and Z.-K. Liu, "Generalized approach
for rapid entropy calculation of liquids and solids", *Phys. Rev. Research* **7**,
L012030 (2025), doi:10.1103/PhysRevResearch.7.L012030, as their SLUSCHI code
(<https://github.com/qjhong/SLUSCHI>) computes it, with an implementation of the published
method that is not part of this repository. The record is `expected/agi_hong_liu.json`.
The recipe: frames
60000..200000, positions averaged over every consecutive 300 fs window (30 frames, the
EntroVAMP lag); for Ag and for I separately, the cutoff at the first minimum of that
element's own $g(r)$, the number $n$ of same-element neighbours within it, atoms with
$n = 0$ dropped, and per element

$$S^{(e)} = -\frac{R}{2}\sum_n \hat p(n)\,\ln\big[\hat p(n) + 10^{-5}\big],\qquad R = 8.314,$$

$$S_\mathrm{config} = \tfrac12 S^{(\mathrm{Ag})} + \tfrac12 S^{(\mathrm{I})}.$$

That gives 3.258 / 2.738 / 1.622 J/(K mol of atoms) for α / β (hcp) / γ (cubic), the
paper's values (full precision in `expected/agi_hong_liu.json`). The records also carry
the variant that keeps the atoms with $n = 0$, 3.5636 / 2.8853 / 1.5154 (the SI's
3.56 / 2.89 / 1.52), and the values under Hong and Liu's 20-window selection rule,
3.0761 / 2.5895 / 1.5457, which the SI uses only as a sensitivity check ("less than
0.2").

`run/02_train.sh` runs from the repository root, and each `configs/train_*.yaml` has
`checkpoint_dir: checkpoints/agi`, so a run lands in `checkpoints/agi/<run>/`, named
`<task_name>_KAg<K>_I1_lag30_seed42_<timestamp>`. `run/03_analyze.sh` reads the positions
`run/02_encode.sh` wrote beside the encoding, because an encode cache holds probabilities
only.

**Runtime.** Analysis is CPU only and dominated by the m-scan over the report window;
memory matters more than cores. On the paper's runs: hcp (140001 report frames × 216 Ag,
K = 4) about 12 min for the entropy step, cubic (140001 × 256 Ag, K = 5) about 17 min, α
0.2 min (the sieve routes it to the exchangeable branch, no m-scan). Parsing a dump takes
about 1 min and writes a ~1.2 GB cache. Training takes 1.5 to 1.8 h per phase on one A100.

## The default route's outputs

With `OWN_DATA=1` (the default route of `run/reproduce.sh`) every report goes to
`_reproduce/` (git-ignored): `entropy_<phase>.json` ($S_{\rm config}$ at $m = 12$, or
$S_{\rm atom}$ where the sieve finds the phase exchangeable), `diagnose/entropy_<phase>.{json,log}`
with the figures, and `svib_<phase>.json`; the models go to `checkpoints/agi/<run>/`, each
recorded in `_reproduce/runs/<phase>.ckpt`, with its encoding in `<run>/encode_cache/`.
Reading a dump writes a parse cache, `.cache_<dump>.npz`, beside it in `$ENTROVAMP_DATA`.

A model trained on a new trajectory is compared with the table statistically, not
exactly. Its state labels differ, so compare $S_{\rm config}$, $S_{\rm pool}$ and the
sieve's verdict (the test that picks $S_{\rm atom}$ or $S_{\rm loc}$), after reading the
diagnosis. $S_{\rm vib}$ is printed beside the paper's value with the difference.

The default route needs the package environment, a CUDA GPU and your own three 400 K NVT
runs as `$ENTROVAMP_DATA/Data/AgI/{alpha,cubic,hcp}-AgI-NVT-400K.dump`. Per phase it trains
one model (`run/02_train.sh`, `configs/train_<phase>.yaml`: your dumps and a GPU), encodes
every frame (`run/02_encode.sh`), computes $S_{\rm config}$
(`run/03_analyze.sh`, `configs/entropy_<phase>.yaml`) and the diagnosis (`run/04_diagnose.sh`:
lag scan, occupancy) from the encoding, and $S_{\rm vib}$ from the dumps
(`run/04_svib.sh`, `configs/svib_<phase>.yaml`). `PHASES=hcp` limits the phases;
`TRAIN_SET`, ..., `SVIB_SET` add `--set` overrides; `--from 04_svib` runs $S_{\rm vib}$ alone.
Its cost: about 1.5 to 1.8 h per phase on one A100 for training, minutes for the rest, 8–9
GB for $S_{\rm vib}$. The two transition entropies it gives are set against the measured
$7.4 \pm 0.5$ J/(K mol).

## The S_vib recipes of AgI and Li₃PS₄

**Li₃PS₄ uses a different $S_{\rm vib}$ recipe, on purpose.** AgI's is the paper's: frames
60000..200000 of each dump (0.6 to 2.0 ns), ONE Hann window over them, the classical
harmonic entropy integrated exactly (`quadrature: exact`) from $E = 0$, with
`low_e_cut_eV: 0`. The Li₃PS₄ configs keep the recipe of the Li₃PS₄ campaign's own
analysis (`docs/experiments/entropy_lps.md`): non-overlapping 2048-frame Hann
segments, power averaged then normalised once, the trapezoid with a 1e-12 eV floor,
and the per-chain equilibration cut. The paper's Li₃PS₄ free-energy curves are
built on those $S_{\rm vib}$ values, and that recipe reproduces them: all nine chains
checked match to better than 1e-6 J/(K mol), the tolerance of the trajectory-backed test.
AgI uses one window and the exact integral because that is what the paper's AgI table
quotes. For the Li₃PS₄ chains the two recipes give nearly the same values; the
measured differences are in `docs/experiments/entropy_lps.md`, "S_vib of the iso
exp-cell chains".

## Retraining from scratch

Retrained from scratch at seed 42, the three models give $S_{\rm config}=9.916$, $1.000$
and $0.720$ J/(K mol AgI) for α, γ and β, against the published 9.916, 1.000 and 0.712,
each phase with the published estimator and states that `entrovamp diagnose` finds usable.
At another seed α can end in a second optimum, with a negative eigenvalue at the training
lag that the diagnosis rejects: judge a retrained model by `entrovamp diagnose` before its
$S_{\rm config}$ is used, then compare it within 7 % of the published value.

## The two windows

`system.yaml` states them once for the three phases. The decision window is
`sieve_frames: 140000`, the training runs' train 120,000 + val 20,000 frames for all three
phases. It is an exact count rather than the fraction 0.7 because 0.7 of 200001 frames
rounds to 140001. The report window is the last 70 % (`start_frac: 0.3`).

## Reading the numbers

**`S_loc` is quoted at the crystallographic first shell, the `m` the spec gives.**
That shell is 12 for the Ag sublattice in all three phases, and `system.yaml` states
it once per phase (`first_shell_cn: {Ag: 12}`); the configs name no `m` at all, and
each report says `m: 12, m_source: "spec"`. That is the convention the AgI entropy table uses.
Nothing chooses `m` from the data. The cubic and hcp reports also carry `S_loc` over
the fixed m grid (`m_scan`) as information beside the quoted value. α never reaches
the conditioned estimator: the sieve finds α exchangeable, so `S_config = S_atom`,
its report has `estimator: "S_atom"`, `S_loc: null` (not evaluated) and no `m_scan`.

Do not read `cn_first_shell` in the report as that `m`. It is a per-run DIAGNOSTIC —
the coordination number inside the first minimum of this run's own g(r) — and for α
it reads **2**, off the mobile Ag sublattice, against the crystallographic **12**
`system.yaml` states. The two are meant to differ, and only the spec's value ever
reaches an estimator (`entropy.pipeline.first_shell_cn` is the diagnostic;
`PhaseSpec.first_shell_cn` is the authority, and its docstring says so).

**α-AgI `S_vib` is diffusion-contaminated.** α is superionic: the VDOS has finite
`g(0)` from the diffusive mode, and the harmonic `S` integrand diverges
logarithmically there. The divergence is integrable, and `quadrature: exact`
integrates it in closed form, so the number no longer depends on a cut: the
trapezoid's first panel, which creeps up by `g(0)·(dE/2)·R·ln 10` per decade the cut
falls (the reason the earlier 2048-frame value was 69.854 at 1e-12 eV but 69.410 at
1e-6 eV), is gone. On this one-window grid (`dE` = 2.95e-6 eV) the trapezoid at
1e-12 eV would give 69.488, 0.006 above the exact value. What the exact
integral does not remove is the dependence on the window: a shorter one resolves less
of the `E → 0` weight, and 2048-frame segments integrated exactly give 69.320. For
hcp and cubic the trapezoid at 1e-12 eV gives 67.041 / 66.542 and 2048-frame segments
integrated exactly 67.117 / 66.542. The masses are Ag 107.8682 and I 126.90447. The
recipe differs from Li₃PS₄'s (2048-frame segments, trapezoid with a 1e-12 eV floor), each being what that
system's numbers were made with.
β (hcp) and γ (cubic), with small `g(0)`, are insensitive to the cut. What no
quadrature can fix is that this is not the `S_vib` of a harmonic solid, and the α row
should not be read as one. `S_e` is out of scope for this package and is absent from
the AgI block in the table too.

## Low-occupancy states at the published K

`run/04_diagnose.sh` reports per-state occupancy. On the paper's models, at the K these
numbers were computed with, some states are barely occupied; the state table lists them as rare
states (below `rare_occupancy`, 0.01), with their share and plug-in bound:

| phase | K_Ag | occupancies below 1% |
| --- | --- | --- |
| cubic | 5 | 0.0057, 0.0021, 0.0029 |
| hcp | 4 | 0.00003, 0.0059 |

Rare is not spurious. Each config carries a lag scan from the training lag (30 frames),
so the script runs the paper's K rule itself: the smallest eigenvalue of the soft
transition matrix stays positive at every lag up to 10 ps, and the spectral-gap check
finds no gap (the largest ratio of consecutive implied timescales at the training lag
is 1.26 for alpha, K = 5; 1.77 for cubic, K = 5; 1.46 for hcp, K = 4; the gap
threshold `gap_max` is 200). It prints:

```
== alpha  lag scan ... smallest eigenvalue lambda_K reaches 0.007 at 8.55 ps
          usable: every check that ran passed
== cubic  lag scan ... smallest eigenvalue lambda_K reaches 0.014 at 8.55 ps
          usable: every check that ran passed
== hcp    lag scan ... smallest eigenvalue lambda_K reaches 0.094 at 8.55 ps
          usable: every check that ran passed
```

The same per-state table gives each state's persistence
at the training lag, `stay@lag`: of the atoms in a state, the fraction in the same
state 30 frames (0.3 ps) later, over the report window:

| phase | rare state: occupancy, stay@lag |
| --- | --- |
| cubic | 0.0057: 0.80; 0.0021: 0.74; 0.0029: 0.60 |
| hcp | 0.0059: 0.71; 0.00003: 0.23 |

So an atom in a rare state is mostly in the same state one training lag later; only
the nearly empty hcp state is not. Two further observations come from a one-off
analysis of the trajectories that is NOT included in this repository and cannot be
rerun from it: that the stays last picoseconds, and that the visits coincide with Ag
hops. Read together, the rare states are minority configurations of the ordered
phases, not labels without content, so `diagnose` lists them as rare states (share,
soft weight, `-p ln p` bound) and does not count them against the run.

**What they carry:** their direct contribution to `S_pool`, which is
`-Sigma p ln p` over those states times `R_GAS` — 0.493 J/(K mol AgI) of cubic's 2.417,
and 0.254 of hcp's 0.945. In `S_pool` terms that is 20% and 27%, which is not small.
The nearly empty hcp state (0.00003, bound 0.002) carries nothing measurable. That
merging all the sub-1% states into their neighbours lowers the quoted `S_loc` as well
is again an observation of the one-off analysis, not something the repository
recomputes; merging would erase configurations the atoms really visit, and it is not
done.

The published K is kept, and the numbers computed with it stand.

## Per-atom versus per-AgI

The runs report per mole of the mobile element; the table is per atom. Each raw
value is halved: α 9.916 → 4.958, cubic 1.000 → 0.500, hcp 0.712 → 0.356.

Your $S_{\rm config}$ is per mole of Ag (per AgI); the AgI entropy table
(`tab:agi_entropy`) is per mole of atoms: halve it (α: $9.916 \to 4.958$), and compare
within 7 % of the published value.
`expected/agi_entropy.json` carries both forms, because a test that checked only
the halves would still pass if the factor were applied twice upstream.
