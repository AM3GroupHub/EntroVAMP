# The experiment contract

This page holds the rules every experiment under `experiments/` follows and the parts the
experiments share: where figures and their data live, what belongs in `system.yaml`, the
`svib` and `diagnose` steps in full, the convention for `S_loc`, and the shape of the
enhanced-sampling experiment. `experiments/README.md` is the short form;
`tests/experiments/test_experiment_contract.py` enforces it.

## One figures tree

An experiment does **not** keep its own `figdata/` or `figures/`: as slots of the
experiments, the same plot-ready array could exist under two experiments and drift
apart, and a reader hunting for a paper figure would have to know which experiment
produced its input. There is one tree, parallel to `experiments/`:

```
figures/
  README.md             every figure and table of the paper, and which directory draws it
  paper_figures.ipynb   run top to bottom -> every figure this repo can draw, in out/<dir>/
  common/               the shared style (paperstyle.py) and the paper's list (paper.py)
  <dir>/draw.py         one per figure or table, named by the paper's numbering, TESTED
  <dir>/figdata/        the arrays it draws, named by ARTIFACT — committed
                        (<=5 MB/file, <=50 MB over every figdata/)
  out/                  generated PDFs and .tex, gitignored
```

The AgI entropy table (`tab:agi_entropy`) draws from its one committed file,
`figures/si/tab_agi_entropy/figdata/tab_agi_entropy.json`. Its neighbor-count values were
computed with an implementation of the published method of Hong and Liu (*Phys. Rev.
Research* **7**, L012030 (2025)) that is not part of this repository
(`docs/experiments/entropy_agi.md`, Commands). The AgI entropy experiment's
`run/03_analyze.sh` and `run/04_svib.sh` write their reports into its git-ignored
`_reproduce/`; `expected/` is this experiment's own assertion surface, not figure data.

## Per-system physics in system.yaml

`first_shell_cn` (the crystallographic first-shell coordination number per element,
which is the `m` at which the published tables quote `S_loc`) and `sieve_frames`
(the decision window the exchangeability verdict is made on) are facts about the
SYSTEM, not analysis settings. They are stated once in `system.yaml` and read by
`entrovamp.entropy.pipeline.run_entropy`; an analysis config may still override
either, which is what a sensitivity scan needs. A config does not have to mention
them to reproduce a published number, and that is the point: the CN was once
repeated in 118 config entries, and the decision window was a fraction that landed
one frame away from the split the published run actually used.

The decision window (`sieve_frames`) and the report window (`skip_frames` or
`start_frac`) are the two halves of one protocol: the exchangeability verdict is made on
the leading, training portion of the trajectory and the numbers are quoted on the
equilibrated remainder. They differ per system, not per method, which is why both sit in
`system.yaml`. A spec states the report window as one of `skip_frames` and `start_frac`,
never both (refused): `run_entropy` lets an absolute cut win over a fraction, so one of the
two would be dead text. For the same reason a config naming either `skip_frames` or
`start_frac` replaces both of the spec's keys (a spec `skip_frames` left beside a config
`start_frac` would silently ignore the config). The two sieve thresholds are overridden
one key at a time, and `sieve_thresh: null` in a config asks for the package default
over a spec's value.

State the decision window as `sieve_frames`, an exact frame count, rather than
`sieve_frac`. There is no
package default, because the window is the run's own training split: one published
campaign trained with `train_ratio` 0.6 and `val_ratio` 0.1 (a window of the first 70 %),
another with 0.24 and 0.04 (28 %); one published phase has a sieve ratio of 0.0021
against the 0.003 gate, and a 28 % window pushed it over.

A phase with no first shell to speak of -- a liquid, a superionic sublattice --
gets no `first_shell_cn` entry, and the absence is the statement: the sieve routes
it to the exchangeable branch from the data. `m: 0` in a config means something
else entirely (report the unconditioned value on a non-exchangeable phase) and is
rejected by the contract test.

## `svib`: classical and quantum S_vib

`entrovamp svib -c configs/svib_<phase>.yaml` parses the velocities, builds the
vibrational DOS once, and integrates it for BOTH oscillators. Every report carries
`"classical"` and `"quantum"` blocks (`S_J_per_mol_K_of_dos`, `F_J_per_mol_of_dos`,
`U_J_per_mol_of_dos`, per mole of atoms) and `"zpe"`; the top-level
`S_J_per_mol_K_of_dos` / `F_...` / `U_...` are the HEADLINE kind's, `"kind"` names it,
and `"selected_by"` says which level chose it and the quadrature.

Which kind is the headline, and which quadrature integrates both, by precedence:

| level | kind | quadrature |
| --- | --- | --- |
| 1. command line | `--kind classical\|quantum` | `--quadrature trapezoid\|exact` |
| 2. the svib config | `kind:` | `quadrature:` |
| 3. the experiment's `system.yaml` | `svib_kind:` | `svib_quadrature:` |
| 4. the driver's default | `classical` | `trapezoid` |

A level that states `null` (`kind: null`, `--set kind=null`) states nothing, and the
next level decides.

The default kind is classical because classical MD pairs with the classical
oscillator (the paper's method); the library functions `thermo.s_vib` / `f_vib` /
`u_vib` keep their own default, `quantum`. When no level states the kind, `entrovamp svib` logs a
WARNING on stderr saying so. State it with `kind:` in the config, `svib_kind:` in
`system.yaml`, or `--kind`. (The quadrature default has not changed, so there is no
warning for it.) Every shipped `svib_*.yaml` states `kind` and `quadrature`, so no
number in this repository depends on a default (checked by
`tests/experiments/test_experiment_contract.py`).

Every key of an svib config:

| key | default | contents |
| --- | --- | --- |
| `md_run` | none | `<system>/<run>` of the repository's `md/` folder (`docs/md.md`, "Runs in the analysis"): the run's manifest supplies `traj_file`, `dt_fs`, `T_K`, `type_map` and, when the run has `t_eq_ps` and no window is stated, `skip_frames`; a value the config also states must agree with the manifest or the run is refused; not with `traj_file`. The report adds `md_run`, `md_files`, `md_settings` |
| `traj_file` | required without `md_run` | a LAMMPS dump with `vx vy vz`, relative to `system.yaml`'s `data_root` under the data root; or a list of the chunk files of ONE run, in run order. In either case a frame whose step is not after the last kept one is dropped and counted (`n_frames_dropped_duplicate`, of which `n_frames_dropped_at_joins` at the start of a chunk; anything beyond one restart frame at a join is logged as a WARNING), and a gap in the kept steps or a file with other atoms is refused (`entrovamp.data.RecordFilter`). The frame just kept written again inside a file (a restart frame repeated, as `dump_modify append` after `read_restart` writes it) is dropped with a WARNING. A drop that is neither that nor the overlap at a chunk join (a step going backwards inside a file, a chunk whose step counter starts again, a chunk that contributes no frame) is refused, naming the file, the steps and the count |
| `accept_out_of_order_frames` | `false` | drop those out-of-order frames instead of refusing the record (a WARNING); the report then carries `accept_out_of_order_frames`, `n_frames_dropped_out_of_order` and the first ones in `dropped_out_of_order`. On the command line: `--accept-out-of-order-frames` |
| `dt_fs` | required without `md_run` | fs between dumped frames; must equal `system.yaml`'s `timestep_fs` |
| `T_K` | required without `md_run` | temperature of the oscillators, K |
| `mass_amu` | each species' standard atomic weight (`ase.data.atomic_masses`) | one number for a single species, else `{element: mass}` for every species; the report's `masses` gives each mass used and its source |
| `low_e_cut_eV` | required | lower integration limit: `> 0` with the trapezoid, `>= 0` with `exact` |
| `kind` | see the precedence | headline kind; both are always computed |
| `quadrature` | see the precedence | `trapezoid`, or `exact` (piecewise-linear DOS integrated in closed form) |
| `route` | `vacf` | velocities -> power spectrum -> DOS (the only route) |
| `window` | `hann` | taper on the record, or on each segment; `none` for none |
| `remove_com` | `true` | subtract the mass-weighted centre-of-mass velocity, frame by frame |
| `segment_frames` | none (one window) | average the spectrum over non-overlapping segments of this many frames |
| `skip_frames` / `start_frac` | none (every frame) | `skip_frames`: the INDEX of the first frame kept, from 0, counted in the de-duplicated record; "frames with time strictly greater than `t_eq`" is `floor(1000 * t_eq_ps / dt_fs) + 1` (1 for `t_eq = 0`; with 10 fs between frames, `skip_frames = 60001` excludes the frame at exactly 0.6 ns and `60000` includes it). `start_frac`: the leading fraction dropped. Not both |
| `on_negative` | `error` | policy for negative energies (`drop` is inert on an rFFT axis) |
| `element` | none | the single species' symbol, checked against the dump |
| `type_map` | `system.yaml`'s | `{lammps type: atomic number}` |
| `max_frames`, `n_workers` | all frames, `min(8, cpus)` | parser limits |
| `report_weight_below_cut` | `true` | report the DOS weight below the cut |
| `out` | none (stdout only) | where the JSON report is written, relative to the working directory |

`skip_frames`, `start_frac` and `segment_frames` are read from the svib config only, never
from `system.yaml`: a system's report window there would silently move every `S_vib`
computed without them. The report's `"zpe"` is always the trapezoid of its bounded, smooth
integrand at the same cut, whichever `quadrature` integrates S, F and U.

Switching the kind from the command line, on the same spectrum:

```sh
cd experiments/entropy_agi
# the config's kind (classical) at the top level
entrovamp svib -c configs/svib_alpha.yaml --set out=null
# the quantum oscillator at the top level instead; out=null so the committed
# report in expected/ that the config's `out:` names is not overwritten
entrovamp svib -c configs/svib_alpha.yaml --kind quantum --set out=null
```

Both runs print both blocks; only the top level and `"selected_by"` differ.

**Without a config.** `entrovamp svib md.dump [chunk2.dump ...] -T 400 --dt-fs 10
--type-map 1:Ag,2:I [--out report.json]` runs the same driver straight on trajectory
files (`entrovamp.svib.svib_from_trajectory`). Its defaults are not the config path's:
`classical`, `exact` from E = 0 (no cut), one Hann window, centre of mass removed,
standard atomic weights; the report's `settings` lists every setting as `stated` or
`default`. `-c` and trajectory files together are refused. `experiments/quickstart/`
runs it on the bundled slice.

## Figure inputs

**Figure code may not read a trajectory, a checkpoint, or a data root.** It reads
exactly two things: everything under its own `figures/<dir>/figdata/`, and
`expected/*.json` read-only. Regenerating a `figdata/` is a separate step, documented in
each `run/` and in the figure's `figdata/provenance.md`.

The second allowance is deliberate: a figure may read a value an experiment pins in its
`expected/*.json` (and its `figdata/provenance.md` names the read) instead of copying it
into its `figdata/`. Some of those values this repository computes and its tests reproduce
(the AgI S_config and S_vib values Fig. 2 and the SI figure `fig:agi_hongliu` draw), others it carries
as records (the Hong–Liu values of Fig. 2, computed outside this repository) or
as published constants (the measured transition entropy of AgI, which Fig. 2 reads; Table
S9's reduction copies it into that table's one figdata file, with the record's sha256, and
a bare test holds the copy to the record);
copying either into a
`figdata/` as well would make a second copy of a pinned number, which is the drift the one
`figures/` tree exists to remove. The
property the rule protects is that a reader with the repository and **no data** can
redraw every figure, and a golden table is committed, so that still holds. Nothing
else under an experiment is readable — not its `configs/`, not its `system.yaml`, not
a `figdata/` of its own, which is why neither of the last two exists any more.

This is checked statically: a `figures/<dir>/draw.py`, `figures/common/*.py` or
`figures/paper_figures.ipynb` mentioning `EncodeCache`, `parse_lammps_dump`, `load_xyz_trajectories`,
`entrovamp.paths`, `torch.load`, `ENTROVAMP_DATA`, a `.yaml` file, a trajectory or
checkpoint path, an absolute path, or a path into an experiment that is not
`expected/*.json` fails the suite — as does a `figdata/` file under a producer's own
name instead of its artifact name (two copies of one number, one of which nothing
reads).

Figures also do **not** compare against published values. Reproducing a published
number is a numeric claim and it is asserted in the test suite, against `expected/`;
a bar chart of ours-beside-theirs adds nothing to it
and was deleted rather than migrated.

## S_loc at a fixed m

Where an experiment reproduces a published table, S_loc is quoted at the paper's $m$,
which covers the first neighbour shell (for Li₃PS₄, $m = 8$ works in α, β and γ alike and is the
smallest $m$ at which S_loc plateaus at the reference temperature, `fig:si_lps_mscan`).
It is an input: `system.yaml` states it per phase and element
(`first_shell_cn`), an `entropy_*.yaml` may override it with `m`, and the report says
which in `m_source`. The package does not choose m from the data: a minimum over m is by
construction at most the value at any single m, so a selected m would make the quoted
number depend on the width of the grid. The report also carries S_loc
over a fixed m grid (`m_scan`) as information; `m_scan: false` in the config skips it.
A phase the sieve calls non-exchangeable with no m given is refused. In a config,
`m: null` or no `m` at all means "use the system spec's `first_shell_cn`"; nothing
picks m automatically. Each entropy experiment's
reference page repeats this in one line so no one has to infer it.

## `diagnose`

`run/04_diagnose.sh` runs `entrovamp diagnose` on the same configs as the analysis step.
In `entropy_agi` it also hands `diagnose` the positions npz
`run/03_analyze.sh` left in `_traj/` (`--set traj_file=...`), so the one log carries the
entropy (S_atom, the sieve, S_loc at the given m, the reported value) beside the state
checks; run 03 first. Besides the keys `entropy` reads, a diagnose config understands `rare_occupancy`,
`diagnose_out`, `traj_npz`/`traj_root`, `lag_scan` with `dt_ps`, `conf_thresh` and
`gap_max`:

| key | default | meaning |
| --- | --- | --- |
| `conf_thresh` | 0.07 (`states.transition.CONF_THRESH`) | floor on `c_norm`, the median over the report window's frames and mobile atoms of the largest state probability, rescaled so that 1/K is 0 and 1 is 1. Below it the softmax does not commit to states and the run is reported not usable. A number in [0, 1); `null` is the default; **0 switches the check off**. K = 1 always passes, and so does an element with no mobile atom (c_norm = 1). |
| `gap_max` | 200 (`states.transition.GAP_MAX`) | the largest ratio of consecutive implied timescales a model may show; above it the spectral-gap check fails (see below). A number >= 1; **0 or `null` switches the check off** (absent is the default). Unlike `conf_thresh`, where `null` means the default, `null` here means off. |
| `rare_occupancy` | 0.01 (`states.transition.RARE_OCCUPANCY`) | argmax share on the report window below which a state is RARE: marked in the state table with its soft weight and the plug-in bound `-p ln p R` on its `S_pool` term in J/(K mol). A number in [0, 1); `null` is the default. Information: it enters no check. |
| `lag_scan.dense_upto_frames` | absent (the published log grid) | add every integer lag from `lag_min` to this value (frames) to the scan's log grid, capped at `lag_max`. A log grid can step over a `lambda_K` that oscillates with a short period; this does not. |

The keys `dead_occupancy`, `dead_states_fail` and `gap_warn` no longer exist; a config
that still carries one is refused with a message naming what replaced it.

`entrovamp diagnose -c cfg.yaml --conf-thresh 0.2` overrides the config. The report's
`confidence` block carries `c_norm`, the raw median max-probability `conf_med` beside it
(both are quoted), the threshold and, on failure, the reason. The threshold applies to
`c_norm` = (median max-probability on the mobile atoms - 1/K) / (1 - 1/K), never to
`conf_med`, because the normalised value means the same at every K and the raw one does
not: a raw 0.30 is c_norm 0.067 at K = 4 and 0.125 at K = 5, and cannot fail at K <= 3
(the raw median is never below 1/K). The default 0.07 is the value the research code's
state gate used when the published models were selected.

`gate.checks` lists four checks with a status and a reason each, and each is
decisive: `usable` is false when any of them fails, and `gate.failed` names it.
`oversplit` and `spectral_gap` together implement the paper's K rule, "the largest K
for which the next eigenvalue is either negative or separated from lambda_K by a large
spectral gap"; `confidence` asks whether the softmax commits to states at all;
`own_motion`, on only for the elements an experiment switches it on for, asks whether a
change of state moves the atom. Each is
switched off on its own: `conf_thresh: 0`, `gap_max: 0`, and the over-split rule by
leaving out the `lag_scan` block (which also leaves out the gap). Rare states are not a
check: they are listed in the state table, because the K rule reads the eigenvalues,
and a state under 1 % of the votes can be real (a hop, an interstitial excursion that
atoms hold for picoseconds).

The over-split check is the lag scan's rule, read at every lag
up to `tmax_ps` (the report gives `n_lags_upto_tmax` and `n_lags_below_thresh`), never
at the training lag alone: a state the chain flips across with a short period has a
positive `lambda_K` at the training lag and a negative one a few lags later.
"Negative" means below the tolerance -0.02 (`thresh`) at any lag up to 10 ps
(`tmax_ps`), not merely below zero. Where `lambda_K` oscillates with the lag, the
default grid of 32 log-spaced lags can step over the deepest dips and underestimate the
minimum (measured on the over-split gamma-Li3PS4 600 K K = 3 model: -0.13 on the grid,
-0.70 on a scan of every lag up to 10 ps; the verdict is the same);
`lag_scan.dense_upto_frames` scans every integer lag up to the value given. Without a
`lag_scan` block that check and the spectral gap are `not run`, not passed, and listed
in `gate.not_run`; the verdict line then reads `usable, but over-splitting was NOT
checked (not run: oversplit, spectral_gap)` (`VERDICT: USABLE, over-splitting NOT
CHECKED` in `diagnosis.log`). Add `lag_scan: {lag_min: <training lag in frames>}` to
run them; every shipped diagnose config of `entropy_agi` carries one.
A check switched off, or a spectral gap with no ratio to judge at K >= 3, is named in
the verdict line the same way, e.g. `usable: every check that ran passed (off:
spectral_gap)` or `(not applicable: spectral_gap)`; at K <= 2 there is never a ratio,
and the line stays silent about it.
`conf_thresh` governs the confidence check only, and the eigenvalue check's own
settings are the block's `thresh` and `tmax_ps`.

The spectral-gap check reads the lag scan's first row (the scan's first lag, the
training lag when the config sets `lag_min` to it, on every cached frame; nothing is
re-estimated; the Markov block of `diagnosis.log` is on the report window and can
differ, and when `lag_min` is not the training lag the check's reason says so). It
forms the implied timescales `t_i = -tau / ln(lambda_i)` of `lambda_2 >= ... >=
lambda_K` and their consecutive ratios `t_i / t_{i+1}`, and fails the model when any
ratio exceeds `gap_max` (a ratio of timescales at the training lag, not a difference
of eigenvalues: at a short lag every slow eigenvalue sits near 1, so eigenvalue gaps
are small where timescales differ a thousandfold): the model resolves processes more
than `gap_max` times faster
than its slow ones, and the eigenvalues above the largest gap support only `gap_index`
states (the reason says "use K <= gap_index"). What it is for: a model that passes the
eigenvalue rule but splits one population in two along a fast internal mode; that
exchange is a real relaxing process, so its eigenvalue stays positive and the sign
rule never fires. No occupancy enters. A finite timescale exists only for an eigenvalue
in (0, 1). An eigenvalue at or above 1 is an infinite timescale (a process that does
not decay: the chain never crosses between some of its states); its ratio to the next
finite timescale is infinite and the check fails, as it does for an eigenvalue a
rounding error below 1. Two infinite timescales have no ratio, so a model whose
non-trivial eigenvalues are a run at 1 with nothing decaying after it has no ratio at
all. An eigenvalue at or below 0 has no timescale and is left out, and the reason says
how many were (a negative one is the over-split check's business). K <= 2, or no
defined ratio at all, is `not applicable`. The check's block in the report carries all
timescales (frames and ps), all ratios, the largest, `gap_index`, `n_left_out`,
`n_infinite` and `gap_max`; the JSON holds numbers or null only, so an infinite
timescale or ratio is null there and `n_infinite` counts them. `states.transition.select_K` applies the same
test by default (the largest K passing both halves of the rule; `gap_max=None` gives
the eigenvalue sign rule alone). On the Li3PS4 points with an encoded larger model
the full rule returns the grid's K at every point; the sign rule alone differs at beta
Li 300, 325 and 350 K, where it returns 3 against 2. (The archived scans
behind `tests/golden/kselect_lps_mft.json` keep only each model's smallest eigenvalue,
so only the sign rule can be read from them.)

Why the default is 200. Among the models of the worked systems, the largest ratio is
at most 5.3 where every state holds well over 1 % of the votes (at most 1.8 for the
AgI models); 5.6 to 13.7 for the beta-Li3PS4 four-state models of
500-575 K, whose smallest state holds 0.6 to 1.3 %; 24 to 130 for the beta-Li3PS4
three-state models whose third state is a rarely occupied, short-lived one (0.2 to
1.2 % of the votes; a real state; the largest, 130, at the lowest temperature where
such a model is used); and 930, 1439 and 1936 for the three over-classified models
(beta-Li3PS4, K = 3, at 350, 325 and 300 K). The default sits between 130 and 930. The
check catches unambiguous over-classification (ratios of order 1000 in the worked
systems against at most 130 for accepted models); a smaller gap is not decided
automatically, and `gap_max` is a setting. In particular, the ratio of a model with a
short-lived rare state grows on cooling (the slow exchange between the populated states
slows down, the rare state's lifetime does not), so at a low enough temperature such a
model can exceed the default, and that system then needs its own `gap_max`.

The own-motion check is for slow framework atoms, whose states can be families of
sites rather than relocations: a model that cuts one family into two halves that every
atom of the family visits relaxes like a real process, so its eigenvalue stays positive
and no timescale ratio stands out, and both eigenvalue rules pass it. The check reads
the trajectory: for each pair of states, theta = P(the atom's displacement over a window
W at a change between them > its displacement over W while it stays), the displacement
being the framework-frame net displacement (frame-to-frame steps wrapped to the minimum
image in the first frame's cell, summed). theta = 0.5 when the label changes without the
atom moving. Two states merge when a pair with at least 300 independent crossings has
theta below `own_motion_cut` (default 0.55, the null 0.5 plus a caged atom's libration),
unless both are Wyckoff sites (states whose committed owners, atoms at least 95 % of the
time in them, number at least `own_motion_wyckoff_frac` = 20 % of the element's atoms:
two committed sites are never merged). The model fails when fewer distinct states than K
remain; the reason gives the components and the merged pairs ("over-split: K=3 -> 2
states {0,1}, {2} (merged theta<0.55: 0-1 (theta=0.5304)); try K=2"), and a pass names
any pair below the cut that the guard kept or that has too few crossings, and the
closest DECIDING pair: among the pairs that are neither two Wyckoff sites nor under the
crossing floor, the one with the smallest theta, and its distance to the cut
(`deciding_pair`, `deciding_margin`; negative when it merged). That margin is how close a
passing model is to failing. K = 1 is `not applicable`, decided before any position is
read; a window shorter than 2 frames is an error. It runs on every cached frame. It is switched on
per element by the system spec, `own_motion_window_ps: {S: 300}` (the window in ps; a
phase may state its own), and a diagnose config's `own_motion_window_ps` overrides it (0
or null: off). Off, it is `passed` with `off: true` and the report carries no
`own_motion` block; the verdict line names it (`off: own_motion`) where a 0 or null
switched it off, and stays silent for an element it was never switched on for, so for
such an element (Li, Ag in the worked systems) nothing in the verdict changes. On but
without a trajectory (no `traj_file`), it is `not run` and the verdict says own motion
was not checked. The report's `own_motion` block carries theta, the crossings, the
window in frames and ps, the cut, the owners per state, the Wyckoff states, the merged
pairs, the pairs the guard kept, the components and the deciding pair with its margin;
`diagnosis.log` prints it as a
table. `select_K` skips a candidate whose record carries a failed own-motion result
(`(lags_ps, eig, own_motion)`) and judges a candidate without one on the other checks.
Cost on a 5 ns Li3PS4 S model (256 atoms, 833,334 frames): about 1 min and up to 14 GB
(the positions are held once in float32 and the displacement is computed 32 atoms at a
time).

**Figures.** Wherever it writes the JSON, `diagnose` also draws, into the same folder,
the figures a model is judged by (`src/entrovamp/diagnose_figures.py`), each from numbers
the diagnosis holds: `per_atom_states_<El>.png` (every atom's argmax state against time,
atoms sorted by dominant state then label entropy, the decision and report windows
marked, the per-atom label entropy strip and the locked / partial / full counts; a long
trajectory is shown every n-th frame, n stated on the axis), `lag_scan_eigenvalues_<El>.png`
(the lag scan, with the tolerance, `tmax_ps`, the training lag and the `oversplit` and
`spectral_gap` verdicts), `implied_timescales_<El>.png` (the same scan as timescales, with
the ratio the gap check reads), `state_populations_<El>.png` (argmax share and soft weight
per state against time, and on the report window, rare states marked), `ck_test_<El>.png`
(the Chapman-Kolmogorov test on the report window at multiples of the training lag) and,
where the own-motion check ran, `own_motion_<El>.png` (theta per pair with the cut, the
crossings, the Wyckoff states and the merged pairs). One colour per state, the same in
every figure. A JSON not named `diagnosis.json` prefixes them with its stem
(`diagnose/entropy_alpha_per_atom_states_Ag.png`). The report gains what they read
(`per_atom_states`, `populations_by_time`, `ck_test`) and `figures: {written, skipped}`;
`diagnosis.log` lists them, with the reason for any figure that could not be drawn, and
a plotting failure never fails the diagnosis. `figures: false` (or `--no-figures`)
draws none; `entrovamp diagnose --figures-only <diagnosis.json>` redraws them from the
JSON alone, except the per-atom figure, which needs the encode cache the JSON names.

**One log, and the entropy in it.** `diagnosis.log` is a run folder's one log after
training's `train.log`, in the form of the research pipeline's `run.log`: Encoding,
Windows, the ELEMENT line, VAMP / Markov-quality statistics, Regime (the four decisive
checks with their numbers, the lag-scan table, the per-state occupancy / soft weight /
stay@lag table, the sieve's decision, the verdict), Geometry, S_loc, Summary, Plots,
Done. With an output, `diagnose` also gives the entropy of the labels it diagnoses: when
the trajectory the labels pair with is named (`traj_file`) and an m is given (`m` in the
config, else the spec's `first_shell_cn`) or the sieve finds the element exchangeable,
it runs the package's `run_entropy` on the same config and writes the run folder's
`entropy/entropy_<El>.json` as `entrovamp entropy` does (never the config's `out`). A
report already there for the same labels file and `cache_key`, start, trajectory (file
names and frame count), report window, m and sieve settings is reused, and the log says
so; `--recompute-entropy` (config `entropy: recompute`)
computes it again, `entropy: false` (`--no-entropy`) skips it. A caller that diagnoses
many models into their run folders sets `log: false`, `figures: false` and
`entropy: false`, so only its JSON lands there and the run folder keeps one log. S_loc is reported at the given m; the
m-table is printed as information with that m marked, and the Summary ends with the one
reported value, `S_config` (S_atom when exchangeable, S_loc at the given m otherwise).
Without the trajectory, or without an m for a non-exchangeable element, the state
checks run and the entropy section says what is missing.

None of this changes an entropy report or an `expected/*.json` value. At the default
every published model clears the confidence check; the closest is alpha-AgI (K = 5,
c_norm 0.117). Set `conf_thresh: 0` to
recover the verdict without this check.

## The enhanced-sampling experiment

`es_agi` (AgI, 380 K) has this shape: `run/01_fetch.sh` links the released models
(`data/released/`, `data/README.md`) into run folders, `02_train.sh` trains the joint
VAMPnet, `03_export.sh` exports the CVs, `04_deck.sh` writes the PLUMED decks, and
`07_md.sh` launches one biased run with this repository's deck and CV files, one run per
call and no queue (shared code: `scripts/es_launch.sh`; the engine and the potential:
`docs/env_es.md`); `08_mliap_latent.sh`, `09_md_latent.sh` and `10_analyze_run.sh` (the
paper's product rule on one run of your own) follow. The runs behind Tables S6 and S7 are
`md/` runs (`md/es/agi`) and are not released; their products are recorded in
`expected/`, and their figures draw from committed arrays. Runs regenerated from
`md/<system>/code/` and the released or a retrained model are statistically equivalent,
not the same bytes.

**`analysis/` is a sixth slot, for `es_*` only.** `tests/experiments/test_experiment_contract.py`
requires it there and nowhere else. It holds the plain Python the analysis layer runs:
a-CNA, the stacking classifier, the product rule and the census. That code names one
campaign's CV label,
thresholds and time origin, so it is experiment code, not package code. `experiments/`
is still not a package: the scripts run those modules as files and the tests load them
by path (`tests/_es.py::load_analysis`). The readers of PLUMED COLVAR files and LAMMPS
dump frames were lifted into `entrovamp.es`. `tests/test_package_invariants.py` keeps that module free of campaign
thresholds and product labels.

**`phase_partition` is the CV's definition, so it lives in `system.yaml`.** It says
which of the head's states belong to which phase: for AgI, states 0-4 are alpha, 5-9
cubic and 10-13 hcp. Training's cross-entropy term reads it to decide which states each
phase block is supervised toward. `entrovamp export-cv` also builds each class CV's
reference block from it. A wrong partition trains a model that points at a different
phase, and training raises no error. (The export does: it refuses a partition that is
not, block for block, the one the checkpoint records.) So it is written once, in the spec, and read
from there. `tests/test_package_invariants.py` refuses a `STATE_PARTITION`-style
constant anywhere in `src/`.

## Not reproducible from data

`Fig1.pdf` (`fig:pipeline`) is a schematic drawn by hand in Figma, not
generated. It has no figure function and no data.
Saying otherwise would be false, so `docs/figures.md` ("Layout") records it,
`figures/README.md` lists it as not drawn, and `figures/paper_figures.ipynb` names it
among the artifacts it does not draw (`figures/common/paper.py`, which also lists the schematic Fig. 5 and the
tables typed in the manuscript, each with its reason).

The neighbor-count baseline values of Fig. 2, Fig. S10 and the AgI entropy table (the estimator of
Q.-J. Hong and Z.-K. Liu, *Phys. Rev. Research* **7**, L012030 (2025), as their SLUSCHI
code computes it) are drawn from committed data and not recomputable here: they were
computed with implementations of the published method that are not part of this
repository, and the committed files (`experiments/entropy_agi/expected/agi_hong_liu.json`,
`figures/si/agi_hongliu/figdata/hong_liu_windows.npz`) are the record.

## The package and the experiments

The package knows how; an experiment knows which. Nothing under `experiments/` defines an
algorithm: an experiment that needs one adds it to `entrovamp` first, with tests. An
enhanced-sampling experiment's `run/` has five steps, `01_fetch`, `02_train`, `03_export`,
`04_deck` and `07_md`; `es_agi` adds three (`08` to `10`: the latent campaign's in-model file and launch, and the analysis
of a run of your own).

Every experiment has five slots: `README.md`, `system.yaml` (read by `entrovamp.spec`),
`configs/`, `run/` (the steps and `reproduce.sh`) and
`expected/`; an `es_*` experiment adds `analysis/`.

Each experiment runs as `bash experiments/<name>/run/reproduce.sh`. It takes `--help`,
`--check` (one line per prerequisite: `ok`, or `missing:` with how to get it), `--dry-run`
(the commands, nothing run), `--route R`, and `--from` / `--to` (a step number or name). Its
exit status is 0 when done, 1 when a prerequisite is missing, 2 for a bad argument, and
otherwise the failing step's. The default route is what a user can run: own MD for the
entropy experiments, a new biased run for the enhanced sampling.
