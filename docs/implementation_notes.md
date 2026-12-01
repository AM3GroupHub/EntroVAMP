# Implementation notes

This page holds the reasons and measurements behind the package's code: why an algorithm
is written the way it is, what it costs, where a number would go wrong, and the layout of
the files it writes, kept out of the code on purpose so that the code stays short.

## cli and top level

* `constants.R_GAS` is 8.314462618 J/(K mol), the 10-digit truncation the source pipeline
  used, kept because every published number was converted with it. The exact SI value is
  8.31446261815324 J/(K mol) ($R = k_B N_A$, both defined constants since 2019); adopting it
  would shift reported J/(K mol) values by $1.8\times10^{-11}$ relative, far below every
  tolerance of the package (the estimator gates run at $10^{-9}$).
* `constants.ORTHO_REL_TOL`: a cell is accepted as orthorhombic when its off-diagonal
  entries are below $10^{-3}$ of the box length. An NPT-equilibrated cell of an
  orthorhombic phase keeps a small residual tilt: one measured cell had about
  $1.2\times10^{-2}$ Å of tilt against a box of about 26 Å ($4.6\times10^{-4}$ relative,
  0.3 % of the 4.2 Å neighbour cutoff). An absolute $10^{-6}$ Å gate would mean "exactly
  diagonal", which no NPT run satisfies.
* `constants.MEV_K_ATOM`: nats to meV/(K atom) is $k_B$ on the meV axis; divided by `R_GAS`
  it gives 96.485 J/(K mol) per meV/(K atom) (the elementary charge times Avogadro's number
  over 1000), which `tests/unit/test_units.py` asserts. An entropy converted twice, or not at all,
  is off by a factor of about 96 and still looks plausible on a plot.
* `geometry.mic`: the triclinic minimum image is the fractional round trip
  `f = d @ inv(H); f -= round(f); d = f @ H`. It returns the nearest image exactly for
  $|d| < w_{\min}/2$, with $w_{\min}$ the minimum perpendicular width of the cell
  (`min_width`, $V / \max_i |a_j \times a_k|$); beyond that it returns a short image, not
  necessarily the shortest (the general case needs a search over the 27 neighbouring
  images). Every neighbour cutoff of the entropy estimators sits far inside $w_{\min}/2$.
  The diagonal fast paths reproduce the per-axis formulas of the research code bit for
  bit, so routing orthorhombic work through `geometry` moves no published number. `frac`
  on a stacked `(T,3,3)` `H` has no such fast path, so a per-frame caller that needs those
  bits divides by the diagonal itself (`entropy.labels.reference_geometry` does).
* `svib.run_svib`, memory. Without `segment_frames` one transform covers the whole record,
  so it is loaded: velocities only, float32, `frames x atoms x 12` bytes, plus
  `vacf_vdos`'s float64 working arrays (`frames x atoms x 24` bytes each). Measured with
  tracemalloc, `vacf_vdos` peaks at 3.7 such float64 copies beyond its float32 input, so the
  one-window path needs about `frames x atoms x 100` bytes at its peak (12 for the record,
  88 for the transform of the frames used): about 9 GB for 200000 frames of 432 atoms. With `segment_frames`
  the record is streamed (`LammpsFrameStream` into `SegmentedSpectrum`) and memory is one
  segment, `segment_frames x atoms x 24` bytes, whatever the record's length; with
  `start_frac` the record's length comes first from a header count
  (`count_lammps_frames`). The report then says `"streamed": true`.
* `svib.ROUTES`: a precomputed DOS file (`entrovamp.thermo.read_dos`) is not a route of the
  svib driver. `read_dos` keeps the file's mode normalisation (phonopy's `3 x natom`, per
  cell) rather than per atom, so a different `dos_modes` and a different "per mole"; it is
  not interchangeable with `vacf`.
* `svib.G0_ADVICE_RATIO`: the summary advises when $g(0)$ exceeds 0.01 of the spectrum's
  peak. A crystal's $g \propto E^2$ keeps $g(0)$ orders of magnitude below the peak; a
  finite $g(0)$ is the diffusive mode, which the
  harmonic model counts as vibration, and separating it takes a model such as 2PT, not a
  low-energy cut.
* `diagnose._occupancy`: the per-state mean soft weight is accumulated in float64. A
  float32 running sum over about $10^8$ entries stops growing near $2^{24}$, which once put
  the mean soft weight of both states of a K = 2 model at 0.119.
* `diagnose`, the sieve margin: the exchangeability verdict decides which estimator
  produces the quoted number and is a threshold on a ratio; one published phase sits at
  0.0021 against the 0.003 gate. An entropy report prints only the ratio and the verdict,
  so `diagnose` prints both gates, both margins and which of the two binds.
* `diagnose`, the best checkpoint: the loss field of a checkpoint file name carries its
  sign and the VAMP-2 loss is negative, so the best checkpoint is the one of largest
  magnitude; reading it the other way selects the worst. `diagnose` asks
  `train.checkpoints.pick_best` and never sorts names itself. On a tie at the 4-decimal best
  loss, `pick_best` takes the first name in sorted order (the earliest epoch for the
  training's zero-padded names).
* `diagnose._lag_scan_settings`: `lag_scan.lag_min` has no default. A default would be one
  campaign's training lag, and at another frame spacing the scan would start too late and
  report "not over-split" without a word. `dt_ps` must agree with the spec's
  `timestep_fs` when both are given.
* `diagnose._pair_covariances`: the Markov block's covariances are accumulated over chunks
  of frames in float64, because `models.vamp_scores.compute_covariances` would flatten and
  copy a 7e5-frame window whole (tens of GB).
* `diagnose._own_motion`: when the own-motion window does not fit in the trajectory the
  check is `not run`. The research code clamped such a window to the trajectory instead,
  which is not the window asked for.
* `diagnose._markov_by_window`, `_trajectory`: the three windows of the Markov block
  (decision window, the frames after it, report window) are the research log's
  `trainval` / `test` / `last70` when the decision window is the training split;
  `cell_max_deviation_A` is the research code's "max dev" (non-zero: the cell breathes
  under NPT).

## data

* `data.__init__`: the torch half of `entrovamp.data` is resolved on first use (PEP 562).
  Importing `entrovamp.data.md_runs` eagerly with torch and lightning took 8 s.
* `data.windows.select_window`, `skip_frames`: a report window given as a frame count, not
  a fraction, because runs of one campaign need not have one length. The campaign that
  motivated it cut the first 600 ps (100000 frames at 6 fs) from runs of 833334, 683334 and
  333334 frames under one "5 ns" label; a fraction would cut a different duration from
  each, and its published values ($n - 100000$ frames exactly) are reproducible only with
  an absolute count.
* `data.lammps_dump`: ASE's pure-Python `lammps-dump-text` reader manages about
  125 frames/s on a 512-atom cell; this parser about 1500-3000 frames/s (mmap, one regex
  sweep for frame starts, numpy text-to-float conversion per atom block).
  `parse_lammps_dump` runs in-process below 2000 frames, because starting the worker pool
  costs about 0.5 s.
* `data.dataset.load_xyz_trajectories`: ASE's reader takes 20+ minutes for a multi-GB,
  $10^5$-frame file, which is why the parse is cached as an npz. The cache is written
  atomically (a temporary file, then `os.replace`) so that two jobs sharing a trajectory
  cannot read each other's half-written zip.
* `data.datamodule.JointDataModule`: validation and test loaders run `CombinedLoader`
  mode `'max_size'` (an exhausted block yields `None` and the Lightning module skips it),
  not `'max_size_cycle'`. The source (`MultiBlockNPZDataModule`) recycled there too,
  harmless there because it scored validation per batch; this package scores VAMP-2 once
  over the whole split, where a recycled block would enter the covariance twice.
* `data.datamodule.JointDataModule._refuse_repeated_codes`: with a `system.yaml` the runner
  requires the block codes to be $0..n-1$, block $c$ being class $c$
  (`train.runner._joint_loss_config`); without one the codes are the CE's
  `phase_by_block`. The CE could supervise two blocks toward one class, but the format
  cannot tell that from a mislabelled file, so a repeated code is refused; merging the two
  blocks instead would pair frames across the join of two unrelated trajectories.
* `data.encode_cache._TRAJ_PATTERNS` includes `traj*.npz`, the name
  `scripts/make_tiny_data.py` and the entropy steps write; the quickstart
  depends on it.
* `data.encode_cache.EncodeCache`: both `states` (argmax) and `probabilities` (soft) are
  exposed because the two populations are not interchangeable: a state can hold a
  sizeable soft weight while winning almost no argmax votes. `box_lengths` accepts a cell
  as orthorhombic by the relative gate `ORTHO_REL_TOL` (above), and the cell must also be
  constant over the window (largest deviation below $10^{-6}$ Å).

## models

* `models.encoder.GETEncoder`: `smooth_cutoff=False` (the default) and `cutoff_inner=None`
  reproduce every model trained before those keys existed (their configs do not state
  them); enable them only for newly trained models (`docs/joint_model.md`). When
  `cutoff_inner` is unset the attribute is 0.0, not None (TorchScript needs a float), and
  `has_cutoff_inner` says whether it is set.
* `models.head.PerElementHead`: an element present in the supercell but not configured
  gives the "single-center, full-graph" mode (e.g. a Li head trained while Li sees
  Li/P/S neighbours as graph context).
* `models.__init__`: `PerSiteVAMPNetModule` and `FeatureHeadModule` are imported lazily, so
  that `import entrovamp.cv` works in the CV-export environment (metatomic and torch, no
  lightning; `docs/env_es.md`); `tests/test_package_invariants.py` pins it.
* `models.lit_module._vamp2_torch` runs in float64: with K = 6 and imbalanced state
  populations the smallest eigenvalues of `A @ B` are about $10^{-15}$, which float32
  (about $10^{-7}$ resolution) cannot represent without spurious O(1) eigenvalues. The
  clamp at 1 matches the bound `vamp_scores._vamp2_from_cov` enforces.
* `models.lit_module._pooled_ce`: `repeat` instead of `repeat_interleave` would mislabel
  every atom of a mixed batch and still train. `_block_ce` with `ce_endpoints='both'`
  doubles the labelled sample count at no extra forward cost (both frames of a pair carry
  the block's class).
* `models.feature_head.read_feature_head` reads two layouts. A research trainer `head.pt`
  is `{'state_dict', 'mu', 'sd', 'K', 'hidden', 'config', 'partition', ...}`: `hidden`
  absent for the linear head, `config['model']['sd_floor']` the floor (default 1e-6),
  `partition` (or `config['train']['state_partition']`) the contiguous class sizes,
  `config['data']` the split. The Lightning checkpoint of `entrovamp train` with
  `model.encoder_type: features` holds the head as `model.head.*` of its state dict; K,
  hidden and sd_floor come from its hyper-parameters, the classes from
  `loss.phase_partition`, the split from the run folder's `training_config.yaml`
  (`data`). A `FeatureStateModel` config holds `num_states_per_element` ({symbol: K}, one
  element), `features: {dim, hidden: [..], sd_floor}` and optionally `atomic_numbers` (the
  element's rows of block 0, for the loss-weight bookkeeping); a checkpoint restores `mu`
  and `sd` with the weights.
* `models.feature_mliap`: `MLES_HILLS_IN` is a test hook: restart was not supported by the
  campaign and the launcher refuses it. Atoms moved between two runs (`displace_atoms`,
  ...) pass the repeat guard; the one-`run` rule stays the user's. HILLS and COLVAR are
  flushed at interpreter exit because the ML-IAP interface has no end-of-run hook; it
  cannot see the LAMMPS timestep either, hence `MLES_DT_PS`.
* `models.feature_mliap.FeatureBiasMixin`: the base class must provide the stock pieces
  of MACE's `LAMMPS_MLIAP_MACE`: `model` (the edge-forces wrapper: `.model`, `.head`,
  `.total_charge`, `.total_spin`), `config`, `device`, `initialized`, `step`,
  `_initialize_device`, `_prepare_batch`, `_update_lammps_data`, `_manage_profiling`.
  `_adopt` is the source's `self.__dict__.update(base.__dict__)` (the stock model's
  wrapper, element_types, rcutfac, dtype, config and MLIAPUnified fields), not a re-run of
  its constructor.

## cv

* `cv.wrappers.EncoderLogits` returns pre-softmax logits because the CVs built on it live
  in logit space.
* `cv.entropy_cv`: the entropy CV is bounded in $[0, \log K]$, so it cannot run away when
  the bias pushes the system into configurations the network never saw; bias it downward
  to crystallise.
* `cv.wrappers`, `cv.entropy_cv`, `cv.metatomic_wrapper` do not use
  `from __future__ import annotations`: with it, TorchScript fails on class-level
  attribute annotations ("Unknown type annotation: 'str'"), and metatomic's
  `_check_annotation_python` sees `List[ForwardRef('System')]` and refuses every export
  (`docs/env_es.md`). `tests/test_package_invariants.py` pins the absence of the import.
* `cv.export`: an export manifest records the exported file's SHA-256 as provenance, not
  as a check. Loading across environments was measured (`docs/env_es.md`).
* `cv.biased.BiasedCalculator.calculate` evaluates the base potential once for energy,
  forces and stress: an NPT barostat's separate `get_stress()` otherwise triggers a second
  base evaluation, doubling the cost (the profiled bottleneck).
* `cv.metad`, the conventions, each settled against `plumed driver` in
  `tests/unit/test_cv_metad_vs_plumed.py` and pinned in `tests/unit/test_cv_metad.py`:
  * deposited height $h = \mathrm{HEIGHT}\,\exp(-V(s) / (k_B\,\mathrm{TEMP}\,(\mathrm{BIASFACTOR} - 1)))$;
  * kernel $h\,(A e^{-d} + B)$ with $d = (\Delta s/\mathrm{SIGMA})^2 / 2$,
    $A = 1/(1 - e^{-6.25})$, $B = -e^{-6.25}/(1 - e^{-6.25})$, cut at $d < 6.25$;
  * PLUMED's $k_B$ and the package's `KB_EV` differ at $1.9\times10^{-7}$ relative, which
    moves a well-tempered height well beyond $10^{-9}$ over a production run, hence
    `PLUMED_KB_EV`;
  * walls: UPPER $\kappa\,((x - \mathrm{AT} + \mathrm{OFFSET})/\mathrm{EPS})^{\mathrm{EXP}}$
    where that ratio is $> 0$, LOWER $\kappa\,((x - \mathrm{AT} - \mathrm{OFFSET})/\mathrm{EPS})^{\mathrm{EXP}}$
    where it is $< 0$; COMBINE $\sum_i c_i (x_i - p_i)^{n_i}$ (COEFFICIENTS, PARAMETERS,
    POWERS);
  * HILLS: `#! FIELDS time <arg> sigma_<arg> height biasf`, `#! SET multivariate false`,
    `#! SET kerneltype stretched-gaussian`, rows `%23.16g` x 5; COLVAR:
    `#! FIELDS time <args>`, rows `' %f'` (time) then `' ' + FMT` per argument; time =
    step x `dt_ps`.

  Against a gridded PLUMED run only the METAD bias differs, by PLUMED's spline error
  (measured in the driver test). `hills_in` equal to the output HILLS path is a RESTART
  and appends. Taking the forces after `update()` is safe: a deposit never writes in place
  into hills a live graph saved, so the force is that of the bias `values()` returned
  (pre-deposit, as PLUMED). `read_hills` refuses `biasf <= 1` (a non-well-tempered file
  would read as zero heights) and multi-CV headers (shuffled columns); the header repeats
  identically on a restart.
* `cv.plumed`: a deck that transcribes a campaign whose height was not $k_BT$ passes
  `height` explicitly, and its header states it in units of $k_BT$ instead of claiming the
  rule. `write_plumed_path` writes the source's `path_hcp` / `path_cubic` deck shape.
* `cv.plumed._positive`, `write_plumed`: a string `sigma` / `height` is for transcribing a
  deck whose literal spelling is part of the record (e.g. `SIGMA=0.002000`). It must be a
  strict decimal literal:
  `" 0.002"` would write `SIGMA= 0.002`, a broken directive, and `"inf"` or `"1_0"` parse
  in Python but not in PLUMED; YAML reads an exponent without a point (`5e-3`) as a
  string, a valid literal that is kept.
* `cv.replay`. Its comparisons:
  heights (the engine, driven step by step with each recorded hill centre at its deposit
  step, computes every height itself; recorded heights are read only to compare); the
  bias at every COLVAR row from hills deposited strictly before that row's step, once from
  the recomputed and once from the recorded hills; walls from the printed wall argument;
  centres (at a deposit row the hill centre is the printed CV); the convention (at deposit
  rows the recorded hills also give the bias with that step's hill included, showing
  which of the two the run printed); heights from the printed bias
  ($h = \mathrm{HEIGHT}\,\exp(-V/(k_BT(\gamma - 1)))$, which holds for a gridded PLUMED run
  too). Measured: the recorded heights of the archived gridded runs carry a spline error
  of at most $3.2\times10^{-5}$ relative; the bias from the recorded hills differs only by
  the spline error of the bias itself. Which engine applied the bias (so whether a grid
  was really used) is the caller's knowledge, not the deck's.
* `cv.replay.replay` returns `{hills: {center_max_abs, center_print_mismatch,
  n_center_rows, height_max_rel, height_from_printed_bias_max_rel,
  first_height_recomputed}, metad_bias: {max_abs, max_abs_recorded_hills,
  max_abs_including_same_step_hill, deposit_max_abs_recorded_hills, grid},
  walls: {<label>_max_abs}, n_hills, n_rows}`: `max_abs` is the bias of the recomputed
  hills at every row, `max_abs_recorded_hills` that of the recorded hills as given,
  `deposit_max_abs_recorded_hills` at every deposit the recorded hills before it at its
  centre against the bias its recorded height was tempered with. In `check`, only the
  bias and the recomputed heights of a gridded run get a grid bound; walls, centres,
  heights from the printed bias and the pre-deposit convention are held to print
  precision in every run. `printed_cv_bias_abs` stands in for `max_abs` /
  `max_abs_recorded_hills` and the convention test (the bias summed at the printed CV
  differs from the bias at the run's own CV by the CV's print rounding times the bias's
  slope, e.g. 6 decimals with the default `%f`); `printed_bias_height_rel` for
  `height_from_printed_bias_max_rel`; comparisons made at full precision keep their own
  tolerances.
* `cv.floored_kl`, the decomposition. With $q^\epsilon_k = \epsilon$ off the reference
  block and the block rescaled by $1 - n_{\rm comp}\,\epsilon$, the divergence splits
  exactly:

  $$
  s_i = \sum_{k \in \rm comp} p_k \log p_k + \sum_{k \in \rm ref} p_k \log\frac{p_k}{\tilde q_k}
  + (-\log\epsilon)\,P_{\rm comp} + P_{\rm ref}\,\big(-\log(1 - n_{\rm comp}\,\epsilon)\big).
  $$

  The phase-progress term $(-\log\epsilon)\,P_{\rm comp}$ makes the CV a reaction
  coordinate; writing $\log p_k$ instead of $\log(p_k/q^\epsilon_k)$ on the complement sets
  $q = 1$ there and deletes it. The shape terms keep the gradient alive in the starting
  basin, where anything depending only on $P_{\rm ref}$ dies as $P_{\rm ref} \to 1$. Both
  come from computing the floored KL directly, never by hand-splitting. The eps domain:
  $1 - n_{\rm comp}\,\epsilon \le 0$ once $\epsilon \ge 1/n_{\rm comp}$ (log $-\infty$ or a
  silent NaN in every CV value and bias force), so `build_log_q_eps` raises. `log_softmax`
  is finite for every finite logit, so an underflowed reference state contributes the
  exact $0 \log 0 \to 0$ limit; there is no clamp on $p$, the floor lives on $q$; non-finite
  logits are a model failure and are refused. The exported CV routes atoms through the
  checkpoint's registered supercell (the TorchScript buffer path); a block of another atom
  count is read through the eager ragged-N z-path, used for measuring a reference and
  never exported.
* `cv.floored_kl`, its functions. `class_mass`: an atom exactly at the floored reference
  reads $n_{\rm block}\,\epsilon$, not 0; a head that has stopped discriminating reads the
  block fraction $n_{\rm block}/K$. `FlooredKLCV.per_atom` is $(N_e,)$ because only the
  headed element has a state assignment; other atoms are graph context that move the CV
  and carry bias forces. `encode_logits` casts inputs to float32, the encoder's
  precision, as the source measured q_ref; on the registered supercell the buffer path and
  the z-path are the same function (`tests/unit/test_models_zpath.py`). `measure_q_ref` runs
  the softmax and pool in float64 over every (frame, headed atom) cell, through the buffer
  path when the block's atomic numbers are the registered supercell, else the z-path; with
  `val_frac` / `test_frac` other than the trained split, q_ref is measured on frames the
  model fitted. `anchor_logits`: the anchors describe the whole trajectory (q_ref the
  unseen frames); a block slightly longer than a multiple of `n_frames` yields one or two
  frames more (the source's rule, kept so the anchors are its). The feature route runs the
  head in float64 (the GNN encoder runs float32), so a measurement on another device moves
  q_ref only at float64 rounding. `FeatureStoreError` is a `KeyError` (a missing row is a
  missing key); the export catches this class, not every `KeyError`.
  `_checkpoint_classes`: `state_partition` is the fork's (counts per class, contiguous).
  `build_floored_kl_cv` refuses a reference block that straddles two classes: a CV floored
  on it would give plausible numbers for a reference that does not exist.

## entropy

* `entropy.conditional`: `S_loc` conditions on atom identity on purpose. An earlier pooled
  estimator, $H(s \mid {\rm cv})$, pooled all centres into one count table and could exceed
  the per-atom baseline `S_atom` at low T (measured: pooled 8.43 against `S_atom` 5.75,
  nats per atom); per-atom conditioning gives `S_loc` $\le$ `S_atom` and $\le$ the pooled
  value by construction, and in the exchangeable (liquid) limit identity adds nothing.
* `entropy.conditional.s_loc_sitefree`, CPU loop: one partition of the $(N, N)$ distance
  matrix to the largest m, then a sort of those columns, replaces one argpartition per m:
  0.71 ms per frame against 5.30 ms for ten argpartitions, N = 192. The neighbour sets are
  the same whenever the m-th and (m+1)-th distances differ (argpartition's order among
  equal keys is unspecified either way). The CPU m-scan then costs about 3.7 ms per frame
  for 192 atoms, about 45 min for a 733k-frame point, which is what `entropy.sloc_gpu` is
  for.
* `entropy.sloc_gpu`: the GPU scan is about 4x faster than the numpy loop. In float64 its
  distance matrix is bit-identical and its joint codes agree wherever the m-th and
  (m+1)-th distances differ. On an A100, fp64 runs at a third of fp32, still far above the
  CPU, which is why float64 is the default.
* `entropy.conditional.s_loc_sitefree`, the int64 guard: the identity-tagged joint code
  reaches $N K (m+1)^K - 1$; at K = 4, m = 32, N = 216 that is about $10^9$, far below
  $2^{63}$, so the guard that drops an overflowing m is defensive for every production
  system (K $\le$ 6, N up to about 900).
* `entropy.conditional.s_loc_sitefree`, a constant cell: a per-frame cell that is constant
  to the last bit is collapsed to one cell (NVT runs store their box as (T, 3, 3)). The
  collapse is a bit-for-bit no-op on the CPU path (numpy's stacked `inv()` equals the
  unstacked one) and makes the GPU scan take the elementwise minimum image instead of the
  fractional round trip.
* `entropy.stats.good_turing_mm_runs`: without the run-collapse, the Good-Turing missing
  mass collapses towards zero on MD data, because a configuration seen once is counted
  once per frame of its dwell: measured 0 % against a true 87.5 %.
* `entropy.labels.axis_density_contrast`: the triclinic branch computes one fractional
  column per axis instead of the whole (T*N, 3) fractional array, the same arithmetic at
  a third of the peak memory (the full array is about 750 MB for a long production run).
* `entropy.pipeline`: the same threshold pair reaches `core.sieve_regime`,
  `assembly.s_config_element` and `diagnose` (through `sieve_thresholds`).
* `entropy.pipeline.first_shell_cn`: the coordination number read off g(r) and the spec's
  crystallographic `first_shell_cn` disagree on purpose: on a superionic phase the g(r)
  of the mobile sublattice gave 2 in one shipped case where the spec states 12.
* `entropy.pipeline.run_entropy`: its `cache` argument lets `diagnose` pass its own encode
  cache, so probabilities and positions are not read twice.

## es

* `es.lammps_frames._bounds_to_cell`: reading a triclinic dump's bounding-box limits as
  cell edges inflates lx by the tilt: for the near-orthogonal AgI cells an error of about
  0.5 %, the same order as the thermal drift the analysis measures.
* `es.lammps_frames.dump_index`: the byte index lets the structural channels read about
  100 of about 800 frames without parsing the rest; only the last offset is checked for
  truncation, so indexing stays one linear pass.
* `es.lammps_frames.read_frame_at` returns coordinates as dumped (unwrapped when the dump
  has `xu yu zu`), because the MSD and frozen-fraction displacement are meaningless on
  wrapped coordinates (a 189 Å unwrapped Ag span was measured in a 29 Å box). Wrapping
  happens later, only where a freud box is needed.
* `es.cv_replay.near_cutoff_pairs`: `GETEncoder` has a hard graph cutoff by default
  (`smooth_cutoff=False`; the vector message does not vanish at `max_radius`), so the CV
  jumps when a pair crosses it (`docs/joint_model.md`), and the run evaluated the CV on
  full-precision positions while the dump holds 6 significant digits. The minimum image
  follows `radius_graph_pbc` (fractional difference minus its rounding).
* `es.cv_replay.rounding_unit`: a dumped coordinate of exactly 0 gets 0.5e-6 instead of
  `%g`'s ~1e-305, a choice of this model kept because the committed rounding records were
  drawn with it.

## states

* `states.own_motion`, the defaults, set empirically. W = 10 lags (the default of
  `own_motion_test` only): a configurational hop is activated and takes about ten training
  lags to complete, below which even real hops read $\theta \approx 0.5$; slower processes
  need a window of their own timescale, which is why `diagnose` takes the window from the
  experiment (`own_motion_window_ps`, e.g. 300 ps for the slow relocations of a framework
  sublattice). $\theta_{\rm cut} = 0.55$: the null 0.5 plus the small libration offset of a
  caged atom. $n_{\min} = 300$ is a floor for statistical reliability (trust $\theta$ only
  with enough independent events), not a frequency prior. Nothing is merged after the
  fact: post-hoc merging is threshold-fragile for frozen frameworks. Mobile cations are
  own-motion dominated and typically trigger nothing; slow framework atoms can.
* `states.own_motion.own_motion_from_displacement`: two committed Wyckoff sites are never
  merged, because a short hop between two adjacent committed sites can also read
  $\theta$ below the cut; a pair with $\theta$ at or above the cut (real displacement, e.g.
  hot S at 800 K) is never merged even without committed owners; a state with no
  committed owners is an over-split sliver or a flickering framework state (P; a hot
  sublattice); M = 1 means a single site and no configurational entropy (S = 0).
* `states.transition`, the lag cut of the sign rule (`tmax_ps`): a fully decayed eigenvalue
  wobbles around zero by a few hundredths at lags of hundreds of picoseconds (sampling
  noise), while every real over-split in the published scans dips within the first
  picosecond.
* `states.transition.implied_timescales` gives a negative eigenvalue no timescale; the
  Markov block of `diagnose` prints $-\tau / \ln|\lambda|$ as the research code did.
* `states.transition.lag_scan`, `log_lags`: the eigenvalues are computed exactly as the scan
  behind the published lag-scan figures computed them; the published scans run from the
  training lag to a quarter of the trajectory, and `lag_grid(dense_upto=None)` is that
  grid. `soft_transition_matrix` is float64 because float32 Gram matrices shift the
  eigenvalues; the hard-label matrix is not inflated at very small lag by the smoothness
  of the soft assignment.

## thermo

* `thermo.harmonic`, quantum or classical: the kind is fixed by the energies the
  vibrational term is combined with. Classical MD samples the classical canonical
  ensemble and pairs with the classical kind; the quantum kind pairs with a quantum
  treatment of the nuclei or a phonon calculation quoted against experiment. Per mode,
  with $x = E/k_BT$,

  $$
  S_q - S_{cl} = \frac{k_B x^2}{24} + O(x^4), \qquad
  F_q - F_{cl} = \frac{k_B T x^2}{24} + O(x^4);
  $$

  the quantum entropy is the larger at every $x$, and the classical S goes to $-\infty$ as
  $T \to 0$.
* `thermo.harmonic`, g is a mode density: $S = (U - F)/T$ holds to rounding by
  construction for either kind and quadrature (the integrands are written in $x$;
  `_exact` forms S as that difference). The reports name the convention,
  `S_J_per_mol_K_of_dos` with `dos_modes`, and keep the ledger
  `dos_modes == weight_negative + weight_below_cut + integrated`, because a per-mode DOS
  read as per-atom gives one third of the entropy under a key that names neither
  convention, and a test that uses one convention on both sides cannot see it.
* `thermo.harmonic`, the exact quadrature: g is linear between samples; per panel
  $[a, b]$ with slope $s$ the classical entropy is

  $$
  S/R = \sum \big[(g_a - s a)\,(F_0(b) - F_0(a)) + s\,(F_1(b) - F_1(a))\big],
  \quad F_0 = E\,(2 - \ln(E/k_BT)), \quad F_1 = E^2\,(3/4 - \ln(E/k_BT)/2),
  $$

  so refining the grid of the same linear DOS leaves the classical result unchanged to
  rounding. The quantum kind adds the trapezoid of the smooth quantum-minus-classical
  remainders (series $r_F = x^2/24 - x^4/2880$, $r_U = x^2/12 - x^4/720$, entropy
  $x^2/24 - x^4/960$), which converges as $dE^2$. The trapezoid stays the default, bit for
  bit, because published numbers were made with it.
  `_X_SERIES = 1e-3`: below it the first omitted series term is below $10^{-22}$; above
  it the direct expression's rounding error is about $10^{-15}$ per mode.
* `thermo.harmonic`, negative energies are a policy (`on_negative`), never sorted and
  clipped: a lattice-dynamics DOS writes an imaginary (unstable) mode as a negative
  frequency, and a velocity spectrum can have a negative lobe from windowing; folding that
  weight onto $E \approx 0$, where the integrand diverges, gives a large fake entropy.
* `thermo.vdos`, the energy axis: without the Jacobian, a phonopy `total_dos.dat` on a THz
  axis (factor $h \cdot 10^{12}$ = 4.1357e-3 eV) would report every extensive quantity
  about 242x too small. The density is normalised per atom (area 3): with the per-mode
  normalisation (area 1), `s_vib(*vacf_vdos(...), T)` was one third of the per-atom
  entropy (`tests/unit/test_thermo_harmonic.py::test_per_atom_is_exactly_three_times_per_mode`,
  `tests/unit/test_thermo_vacf.py::test_vacf_vdos_is_normalized_per_atom_and_on_the_right_axis`).
* `thermo.vdos.vacf_vdos`: segment densities are averaged un-normalised and the mean is
  normalised once (as Welch does, and as that independent analysis does) rather than each
  segment normalised; on the halide's records in 2048-frame segments the two differ by at
  most 1.5e-4 J/(K mol). `remove_com` removes 3 rigid translations, so the record carries
  $3N - 3$ modes; normalising to $3N$ overstates the count by $1/N$ (0.195 % at N = 512,
  0.125 J/(K mol) on 64 J/(K mol)), named and not corrected. A Hann taper avoids the step
  at the periodic seam, whose leakage lands at low frequency; a drifting cell (no
  centre-of-mass removal) puts a spurious peak at $E \approx 0$; a too-coarse dt aliases
  high-frequency modes onto low energies.
* `thermo.vdos.SegmentedSpectrum`, measured against `vacf_vdos(..., segment_frames=n)`: the
  energy axis bit for bit; g equal to $10^{-12}$ of the peak, tail bins differing by
  about 6e-22 absolute on a 265 per eV peak, because numpy's sum over atoms (the centre of
  mass) rounds with the array's memory alignment.

## train

* `train.runner.check_vamp2_mode`: a per-block module fed mixed batches would pool its
  VAMP-2 at `lambda_ce = 0` without saying so, hence the refusal.
* `train.runner._joint_loss_config`: a builder writes phase codes $0..n-1$ whatever dump
  went where, so only `block_names` can catch a swapped pair of blocks; npz files older
  than that key are trusted with a warning. An element absent from block 0 would index
  past the embedding table, hence its refusal.
* `train.runner.run_training`, `_run_folder`: `checkpoint_dir` has no default because one
  config commonly serves several element heads and a shared default would mix their
  checkpoints. Under DDP every rank runs `run_training`; only rank 0 claims the folder
  (`_2`, `_3` suffixes for a same-second name), and the other ranks compute the plain name
  with their own clock and create nothing. `build_trainer` requires the epoch count
  because the source raised without it and a default would turn a misspelt key into a
  short run.
* `train.checkpoints`: the filename's loss carries its sign; the same file stores
  `best_model_score = tensor(-1.3602)` for monitor `val/loss` (verified against a
  production checkpoint). See `diagnose`, the best checkpoint, above.
* `train.checkpoints.pick_best`: the first-in-name-order tie rule is the rule of the
  research code's re-encode selector (first maximum over sorted names). No rule recovers
  which of several tied files an existing cache was encoded with: the research campaigns
  picked by other means (an unsorted glob in one, by hand in another), and one archived
  three-way tie was encoded with its middle epoch. A cache written by
  `entrovamp.encode.run_encode` records its checkpoint.
* `train.train_log.TrainLog`: `train/loss_epoch` (Lightning's epoch mean) equals the
  module's `train_metrics['loss'].compute()`, measured.

## scripts

### Drivers and builders

* `scripts/build_joint_dataset.py`, `equipartition`: the check reads the frames after the
  skip, because on the first 0.5 ps of a fresh run the source measured $m \langle v^2 \rangle$
  2.004 against 1.176, which would fail a correct type map.
