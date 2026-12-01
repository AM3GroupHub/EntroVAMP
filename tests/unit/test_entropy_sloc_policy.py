"""S_loc is quoted at the m the caller gives; the m grid is an information table.

The neighbour count is an input -- the config's ``m``, else the spec's
``first_shell_cn`` -- recorded with ``m_source``. Nothing selects an m from the data
(a minimum over m is by construction <= the value at any single m, so it would quote a
number that depends on the grid), and a non-exchangeable element with no m is refused.
"""
import logging

import numpy as np
import pytest

from entrovamp.entropy import conditional
from entrovamp.entropy.pipeline import entropy_report, s_loc_scan


def _cuda() -> bool:
    """Collected at import time so the GPU tests SKIP on a machine without a device
    rather than fail -- and that skip is registered in conftest.ALLOWED_SKIPS, which
    an inline `pytest.skip` was not, so it used to turn a CPU-only clone red."""
    from entrovamp.entropy import sloc_gpu
    return sloc_gpu.available()


def _field(n_frames=240, n_atoms=12, K=3, seed=0):
    """A non-exchangeable field: each atom prefers its own state.

    With few frames and many atoms the conditioned estimate is legitimately
    undersampled and every grid row fails MM_GATE, so the tests below accept a
    gated result as a valid outcome rather than demanding a finite number.
    """
    rng = np.random.default_rng(seed)
    pref = np.arange(n_atoms) % K
    states = np.empty((n_frames, n_atoms), dtype=np.int64)
    for i, p in enumerate(pref):
        flip = rng.random(n_frames) < 0.15
        states[:, i] = np.where(flip, rng.integers(0, K, n_frames), p)
    side = int(np.ceil(n_atoms ** (1.0 / 3.0)))
    lattice = np.array([[x, y, z] for x in range(side + 1)
                        for y in range(side + 1) for z in range(side + 1)],
                       dtype=float)[:n_atoms] * 4.0
    cell = np.diag([4.0 * (side + 1)] * 3)
    pos = lattice[None].repeat(n_frames, 0) + rng.normal(0, 0.12, (n_frames, n_atoms, 3))
    return pos, states, cell, K


def _well_sampled():
    """Small state space, many frames: the gate should pass, so the ordering
    assertions actually bite instead of skipping."""
    return _field(n_frames=1500, n_atoms=6, K=2, seed=1)


def test_the_given_m_is_reported_and_the_grid_is_only_information():
    pos, states, cell, K = _field()
    grid = conditional.sloc_scan_grid(states.shape[1])
    given = grid[-1]

    out = s_loc_scan(pos, states, cell, K, m=given)
    assert out["m_used"] == given
    # the full grid ran, as information, and the given m is one of its rows
    assert {int(m) for (m, _, _) in out["scan"]} >= set(grid)
    row = next(r for r in out["scan"] if int(r[0]) == given)
    assert out["S_loc_nats"] == row[1] and out["mm"] == row[2]
    # and nothing that selects among the rows is reported
    assert set(out) == {"S_loc_nats", "m_used", "mm", "gated_out", "scan",
                        "r_scan_max"}


def test_a_given_m_outside_the_grid_is_added_to_the_table():
    pos, states, cell, K = _well_sampled()
    grid = conditional.sloc_scan_grid(states.shape[1])
    off_grid = next(m for m in range(1, states.shape[1]) if m not in grid)
    out = s_loc_scan(pos, states, cell, K, m=off_grid)
    assert [int(r[0]) for r in out["scan"]] == sorted(set(grid) | {off_grid})


def test_the_value_at_m_does_not_depend_on_the_rest_of_the_grid():
    """`m_scan: false` evaluates the given m alone, and it is the same number: the
    grid is information beside the quoted value, never an input to it."""
    pos, states, cell, K = _well_sampled()
    grid = conditional.sloc_scan_grid(states.shape[1])
    checked = 0
    for m in grid:
        full = s_loc_scan(pos, states, cell, K, m=m)
        alone = s_loc_scan(pos, states, cell, K, m=m, scan=False)
        assert [int(r[0]) for r in alone["scan"]] == [m]
        assert alone["S_loc_nats"] == full["S_loc_nats"], m
        assert alone["mm"] == full["mm"], m
        checked += 1
    assert checked == len(grid) >= 2


def test_nothing_selects_a_minimum_over_m():
    """The removed selectors are gone from the package, and on a field whose grid
    minimum sits at another m the report quotes the given m."""
    import entrovamp.entropy.conditional as cond
    import entrovamp.entropy.pipeline as pipe
    for name in ("select_sloc_scanmin", "select_sloc_primary", "sloc_m_grid"):
        assert not hasattr(cond, name), name
        assert not hasattr(pipe, name), name

    pos, states, cell, K = _well_sampled()
    grid = conditional.sloc_scan_grid(states.shape[1])
    rep = entropy_report(states, pos, cell, K, sieve_states=states[:500], m=grid[0])
    assert rep["regime"] == "non-exchangeable", rep["sieve_ratio"]
    table = {row["m"]: row["S_loc"] for row in rep["m_scan"]}
    assert min(table.values()) < table[grid[0]], (
        "the fixture must have its grid minimum at another m, or this proves nothing")
    assert rep["m"] == grid[0] and rep["S_loc"] == table[grid[0]]
    assert rep["S_config"] == rep["S_loc"] and rep["estimator"] == "S_loc"


#: Report keys the scan-minimum policy carried, gone with it.
REMOVED_KEYS = {"S_loc_scanmin", "m_scanmin", "mm_scanmin", "scanmin_gated_out",
                "m_policy"}
#: The report's keys, exactly (``run_entropy`` adds its bookkeeping beside them).
REPORT_KEYS = {"N", "K", "T", "regime", "sieve_ratio", "sieve_window", "sieve_thresh",
               "sieve_floor_J", "sieve_thresholds_default", "m", "m_source", "mm",
               "gated_out", "S_pool", "S_atom", "S_loc", "S_config", "estimator",
               "m_scan", "r_scan_max", "r_mic_exact", "units"}


def _exchangeable_field():
    """Every atom independently uniform: identity carries nothing, so the sieve
    says exchangeable."""
    rng = np.random.default_rng(7)
    T, N, K = 400, 8, 2
    states = rng.integers(0, K, (T, N))
    pos = rng.random((T, N, 3)) * 10.0
    return pos, states, np.diag([10.0] * 3), K


@pytest.mark.parametrize("exchangeable", [False, True])
def test_the_report_keys_are_the_contract_and_the_scan_minimum_is_gone(exchangeable):
    pos, states, cell, K = _exchangeable_field() if exchangeable else _well_sampled()
    rep = entropy_report(states, pos, cell, K, sieve_states=states[:200], m=4)
    assert (rep["regime"] == "exchangeable") == exchangeable, rep["sieve_ratio"]
    assert set(rep) == REPORT_KEYS
    assert not REMOVED_KEYS & set(rep)


def test_an_m_outside_the_scan_is_an_explicit_error():
    pos, states, cell, K = _field()
    with pytest.raises(ValueError, match="not in the scan"):
        s_loc_scan(pos, states, cell, K, m=states.shape[1] + 5)
    with pytest.raises(ValueError, match="m >= 1"):
        s_loc_scan(pos, states, cell, K, m=0)
    with pytest.raises(ValueError, match=">= 0"):
        entropy_report(states, pos, cell, K, m=-1)


@pytest.mark.parametrize("bad", [True, False, np.True_, 8.5, -1, -2.0, "8", float("nan"),
                                 [8]])
def test_an_m_that_is_not_a_neighbour_count_is_refused_not_coerced(bad):
    """`m: true` would become 1 through int(), 8.5 would become 8: refused instead, on
    both branches (the exchangeable one records m, so it must be a count too)."""
    pos, states, cell, K = _well_sampled()
    with pytest.raises(ValueError, match="m must be a neighbour count"):
        entropy_report(states, pos, cell, K, sieve_states=states[:500], m=bad)
    xpos, xstates, xcell, xK = _exchangeable_field()
    with pytest.raises(ValueError, match="m must be a neighbour count"):
        entropy_report(xstates, xpos, xcell, xK, sieve_states=xstates[:200], m=bad)
    with pytest.raises(ValueError, match="m must be a neighbour count"):
        s_loc_scan(pos, states, cell, K, m=bad)


def test_an_integral_m_of_another_numeric_type_is_the_same_count():
    pos, states, cell, K = _well_sampled()
    ref = entropy_report(states, pos, cell, K, sieve_states=states[:500], m=4)
    for m in (4.0, np.int64(4), np.float32(4.0)):
        rep = entropy_report(states, pos, cell, K, sieve_states=states[:500], m=m)
        assert rep["m"] == 4 and type(rep["m"]) is int and rep["S_loc"] == ref["S_loc"]


def test_a_non_exchangeable_element_without_an_m_is_refused_naming_both_ways():
    pos, states, cell, K = _well_sampled()
    with pytest.raises(ValueError, match="non-exchangeable") as err:
        entropy_report(states, pos, cell, K, sieve_states=states[:500])
    assert "`m:" in str(err.value) and "first_shell_cn" in str(err.value)


def test_the_report_names_the_m_it_used_and_where_it_came_from():
    pos, states, cell, K = _well_sampled()
    rep = entropy_report(states, pos, cell, K, sieve_states=states[:500], m=2)
    assert rep["regime"] == "non-exchangeable"
    assert rep["m"] == 2 and rep["m_source"] == "argument"
    assert [row["m"] for row in rep["m_scan"]] == conditional.sloc_scan_grid(
        states.shape[1])
    tagged = entropy_report(states, pos, cell, K, sieve_states=states[:500], m=2,
                            m_source="spec")
    assert tagged["m_source"] == "spec" and tagged["S_loc"] == rep["S_loc"]
    one = entropy_report(states, pos, cell, K, sieve_states=states[:500], m=2,
                         m_scan=False)
    assert one["m_scan"] == [{"m": 2, "S_loc": rep["S_loc"], "mm": rep["mm"]}]
    assert one["S_loc"] == rep["S_loc"] and one["S_config"] == rep["S_config"]


def test_the_exchangeable_branch_evaluates_no_s_loc_and_records_the_given_m():
    """Identity carries nothing there: S_config is S_atom, S_loc is not evaluated
    (null, never S_atom standing in for a number nobody computed) and no table runs.
    The given m is still recorded, with its source."""
    pos, states, cell, K = _exchangeable_field()
    rep = entropy_report(states, pos, cell, K, sieve_states=states[:200], m=4)
    assert rep["regime"] == "exchangeable", rep["sieve_ratio"]
    assert rep["estimator"] == "S_atom" and rep["S_config"] == rep["S_atom"]
    assert rep["S_loc"] is None and rep["mm"] is None and rep["m_scan"] is None
    assert rep["gated_out"] is False
    assert rep["m"] == 4 and rep["m_source"] == "argument"
    # no m is needed on this branch
    bare = entropy_report(states, pos, cell, K, sieve_states=states[:200])
    assert bare["m"] is None and bare["m_source"] is None
    assert bare["S_config"] == rep["S_config"]
    # and the report is still valid JSON, with nulls rather than NaN
    import json
    json.loads(json.dumps(rep))


def test_m_zero_conditions_on_no_neighbour_which_is_s_atom():
    """`m = 0` is a neighbour count like any other: an empty count vector leaves
    H(s_i | identity_i), which is S_atom. The table keeps its grid rows beside it."""
    pos, states, cell, K = _well_sampled()
    rep = entropy_report(states, pos, cell, K, sieve_states=states[:500], m=0)
    assert rep["regime"] == "non-exchangeable", rep["sieve_ratio"]
    assert rep["m"] == 0 and rep["S_loc"] == rep["S_atom"] and rep["mm"] == 0.0
    assert rep["S_config"] == rep["S_atom"] and rep["estimator"] == "S_loc"
    ms = [row["m"] for row in rep["m_scan"]]
    assert ms[0] == 0 and ms[1:] == conditional.sloc_scan_grid(states.shape[1])
    assert rep["m_scan"][0]["S_loc"] == rep["S_atom"]
    alone = entropy_report(states, pos, cell, K, sieve_states=states[:500], m=0,
                           m_scan=False)
    assert alone["m_scan"] == [rep["m_scan"][0]] and alone["r_scan_max"] is None


def test_a_gated_given_m_is_reported_not_silently_replaced(caplog):
    """The caller gave that m: report it, flag it, warn -- do not substitute."""
    # 6 atoms, K=3, few frames: the largest m is badly undersampled.
    pos, states, cell, K = _field(n_frames=40, n_atoms=6, K=3, seed=3)  # undersampled on purpose
    grid = conditional.sloc_scan_grid(states.shape[1])
    caplog.set_level(logging.WARNING, logger="entrovamp.entropy.pipeline")
    out = s_loc_scan(pos, states, cell, K, m=grid[-1])
    assert out["m_used"] == grid[-1]          # not replaced by 0 or by another m
    assert out["gated_out"], "this fixture is undersampled on purpose"
    assert out["mm"] > conditional.MM_GATE    # that is WHY it is flagged
    # the reported value is the scan's own row for that m, unchanged
    row = next(r for r in out["scan"] if int(r[0]) == grid[-1])
    assert out["S_loc_nats"] == row[1] and out["mm"] == row[2]
    assert np.isfinite(out["S_loc_nats"])
    assert out["S_loc_nats"] != 0.0
    # the caller is told, in the log -- silence here is how a published S_loc at an
    # undersampled m would look exactly like a good one
    assert any("missing mass" in r.getMessage() and r.levelno >= logging.WARNING
               for r in caplog.records), caplog.text


def test_the_written_report_is_valid_json_even_when_gated(tmp_path):
    """json.dumps writes a bare NaN, which strict parsers reject."""
    import json

    pos, states, cell, K = _field()          # undersampled -> gated rows
    rep = entropy_report(states, pos, cell, K, sieve_states=states[:60], m=2)
    text = json.dumps(rep, indent=2, sort_keys=True)
    assert "NaN" not in text and "Infinity" not in text

    def _strict(c):
        raise AssertionError(f"non-JSON constant in the report: {c}")

    json.loads(text, parse_constant=_strict)


def test_report_mm_survives_a_non_finite_missing_mass(monkeypatch):
    """Regression for the `_jsonable` routing on `report["mm"]`.

    Reverting that one field to the bare `"mm": mm` leaves the rest of the suite
    green, so this pins it directly: a report whose given-m row carries a
    non-finite missing mass must still serialise to valid JSON, with `mm: null`.

    Route taken: MONKEYPATCH `conditional.s_loc_sitefree`, not construct real
    data. Every mm this package actually produces comes from
    `stats.good_turing_mm`/`good_turing_mm_runs`, which is `count(==1) / tot` on
    integer counts with `tot > 0`, or the literal `0.0` sentinel when `tot <= 0` --
    always finite by construction. So no real (positions, states, cell) input can
    drive a scan row's mm non-finite through `entropy_report`; a scan with one
    non-finite row is enough to exercise the guard.
    """
    import json

    from entrovamp.entropy import conditional, pipeline

    # Two atoms locked into one state, two into the other: Sa ~ 0 (locked),
    # Spool = ln 2 (both states equally populated overall) -- comfortably
    # non-exchangeable, so entropy_report takes the s_loc_scan branch rather than
    # the exchangeable shortcut that never calls it.
    T, N, K = 20, 4, 2
    states = np.zeros((T, N), dtype=np.int64)
    states[:, 1] = 1
    states[:, 3] = 1
    pos = np.zeros((T, N, 3))
    cell = np.diag([10.0] * 3)

    def fake_s_loc_sitefree(positions, st, Lv, K, m, m_grid=None, stride=1,
                            device=None):
        # m=2 is the only point sloc_scan_grid(N=4) admits (clipped to 1..N-1=3).
        # Its S_loc is finite; its missing mass is not.
        return {"scan": [(2, 0.5, float("nan"))], "dropped": []}

    monkeypatch.setattr(conditional, "s_loc_sitefree", fake_s_loc_sitefree)

    rep = pipeline.entropy_report(states, pos, cell, K, m=2)
    assert rep["regime"] == "non-exchangeable"       # else the fake is never called
    assert rep["m"] == 2 and rep["gated_out"]
    assert rep["mm"] is None

    text = json.dumps(rep)
    assert "NaN" not in text

    def _strict(c):
        raise AssertionError(f"non-JSON constant in the report: {c}")

    json.loads(text, parse_constant=_strict)         # round-trips without raising


def test_an_exact_decision_window_beats_a_fraction(tmp_path):
    """`sieve_frames` pins the decision window; `sieve_frac` only approximates it.

    The published verdict was made on a specific training split. A fraction lands
    near it, not on it: on hcp-AgI, sieve_frac=0.28 produced sieve_ratio 0.0484
    against the archive's 0.0290 -- the same verdict, both being far above the
    threshold, but not the same window. Where a split is documented in frames, the
    experiment should say so.
    """
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)

    def cache(n_frames):
        """One run of the first `n_frames` frames of the same trajectory."""
        run = tmp_path / f"run{n_frames}"
        run.mkdir()
        st, ps = states[:n_frames], pos[:n_frames]
        np.savez(run / "probs.npz",
                 **{"probs__Ag": np.eye(K, dtype=np.float32)[st],
                    "traj_lengths": np.array([len(st)]),
                    "element_symbols": np.array(["Ag"]),
                    "n_per_e_keys": np.array(["Ag"]),
                    "n_per_e_values": np.array([st.shape[1]])})
        np.savez(run / "traj.npz", positions=ps.astype(np.float32),
                 cells=np.broadcast_to(cell, (len(ps), 3, 3)).astype(np.float32),
                 atomic_numbers=np.full(st.shape[1], 47))
        return {"run_dir": str(run), "traj_file": str(run / "traj.npz"),
                "element": "Ag", "m": 2}

    long_run, short_run = cache(400), cache(300)

    # THE POINT: the two runs share their leading frames, so an exact decision window
    # sees the same 112 frames in both and must return the SAME sieve_ratio. The same
    # stated fraction sees 112 frames in one and 84 in the other, and does not.
    exact_long = run_entropy({**long_run, "sieve_frames": 112})
    exact_short = run_entropy({**short_run, "sieve_frames": 112})
    assert exact_long["sieve_frames"] == exact_short["sieve_frames"] == 112
    assert exact_long["sieve_window"] == exact_short["sieve_window"] == "separate"
    assert exact_long["sieve_ratio"] == pytest.approx(exact_short["sieve_ratio"],
                                                      rel=1e-12)

    frac_long = run_entropy({**long_run, "sieve_frac": 0.28})
    frac_short = run_entropy({**short_run, "sieve_frac": 0.28})
    assert frac_long["sieve_frames"] == 112 and frac_short["sieve_frames"] == 84
    assert frac_long["sieve_ratio"] != pytest.approx(frac_short["sieve_ratio"],
                                                     rel=1e-9)
    # where the fraction happens to land on the count, the two parameterisations agree
    # exactly -- so the difference above is the WINDOW, not two estimators
    assert frac_long["sieve_ratio"] == pytest.approx(exact_long["sieve_ratio"],
                                                     rel=1e-12)
    for rep in (frac_long, frac_short):
        assert rep["sieve_window"] == "separate"

    with pytest.raises(ValueError, match="must be within"):
        run_entropy({**long_run, "sieve_frames": 10_000})
    with pytest.raises(ValueError, match="must be within"):
        run_entropy({**long_run, "sieve_frames": 0})


def test_an_absolute_leading_cut_beats_a_fraction_when_runs_differ_in_length():
    """The LPS campaign cuts 600 ps, and its runs are not all the same length.

    833334, 683334 and 333334 frames all appear under one "5 ns" label, and every
    archived T is exactly n - 100000. A fraction cuts a different duration from each,
    so an absolute skip is the only parameterisation that reproduces them.
    """
    from entrovamp.data import select_window

    for n in (833334, 683334, 333334):
        w = select_window(n, skip_frames=100000)
        assert w.start == 100000
        assert n - w.start == n - 100000
        # the fraction that happens to match this run only matches this run
        frac = select_window(n, start_frac=0.12)
        if n != 833334:
            assert frac.start != 100000

    with pytest.raises(ValueError, match="within"):
        select_window(1000, skip_frames=1000)


requires_cuda = pytest.mark.skipif(
    not _cuda(), reason="no CUDA device: the GPU scan is optional")


def _agree_exactly(pos, st, cell, K):
    """Run the scan on both devices and return (cpu, gpu) results."""
    from entrovamp.entropy.conditional import s_loc_sitefree, sloc_scan_grid
    grid = sloc_scan_grid(st.shape[1])
    cpu = s_loc_sitefree(pos, st, cell, K, grid[0], m_grid=grid, stride=1)
    gpu = s_loc_sitefree(pos, st, cell, K, grid[0], m_grid=grid, stride=1,
                         device="cuda")
    return cpu, gpu


@requires_cuda
def test_gpu_scan_matches_the_cpu_scan_bit_for_bit():
    """The GPU path must not be a second implementation of the estimator.

    It produces the joint codes; the entropy is assembled by the same shared code, so
    with float64 and no exactly-degenerate distances the two agree bit for bit.
    Measured 4.1x faster on an A100 for 192 atoms.
    """
    rng = np.random.default_rng(3)
    N, K, T = 64, 3, 300
    cell = np.diag([18.0, 18.0, 18.0])
    pos = rng.random((T, N, 3)) * 18.0
    st = rng.integers(0, K, (T, N))
    cpu, gpu = _agree_exactly(pos, st, cell, K)
    assert [tuple(r) for r in cpu["scan"]] == [tuple(r) for r in gpu["scan"]]
    assert cpu["S_loc_nats"] == gpu["S_loc_nats"]


@requires_cuda
@pytest.mark.parametrize("kind", ["constant", "breathing", "triclinic"])
def test_gpu_scan_matches_the_cpu_scan_on_a_per_frame_cell(kind):
    """The shape the pipeline ACTUALLY produces: EncodeCache.cell is always (T,3,3).

    A fixed (3,3) cell is the one shape no run in this package stores, so a GPU test
    that only uses it certifies nothing. Every NVT run hands the scan T copies of the
    same box; an NPT run hands it a breathing one. The first version of the GPU scan
    took the triclinic branch for all three of these and contracted the cell against
    the CENTRE-ATOM axis instead of the frame axis -- a RuntimeError when the batch
    size differed from N, and silently wrong numbers when it happened to equal it.
    """
    rng = np.random.default_rng(3)
    N, K, T = 48, 3, 120
    st = rng.integers(0, K, (T, N))
    unit = rng.random((T, N, 3))
    if kind == "constant":
        cell = np.broadcast_to(np.diag([18.0] * 3), (T, 3, 3)).copy()
    elif kind == "breathing":
        L = 18.0 + 0.3 * np.sin(np.arange(T) / 7.0)
        cell = np.zeros((T, 3, 3))
        cell[:, [0, 1, 2], [0, 1, 2]] = L[:, None]
    else:
        base = np.array([[18.0, 0.0, 0.0], [1.5, 17.0, 0.0], [0.9, -1.1, 19.0]])
        cell = base[None] * (1.0 + 0.01 * np.sin(np.arange(T) / 5.0))[:, None, None]
    pos = np.einsum("tnk,tkl->tnl", unit, cell)

    cpu, gpu = _agree_exactly(pos, st, cell, K)
    assert [tuple(r) for r in cpu["scan"]] == [tuple(r) for r in gpu["scan"]]
    assert cpu["r_scan_max"] == gpu["r_scan_max"]


@requires_cuda
def test_gpu_sees_a_constant_per_frame_cell_collapsed_to_one_cell():
    """The collapse that puts a (T,3,3) NVT box back on the elementwise fast path.

    Without it the CPU takes `d - L*round(d/L)` while the GPU takes the fractional
    round-trip, whose last bits differ; near a near-tie that is a different
    neighbour. The collapse is the reason the case above is bit-exact and not merely
    close, so it is asserted on the box itself.
    """
    rng = np.random.default_rng(0)
    T, N, K = 30, 20, 2
    one = np.diag([12.0, 13.0, 14.0])
    stacked = np.broadcast_to(one, (T, 3, 3)).copy()
    pos = rng.random((T, N, 3)) * 12.0
    st = rng.integers(0, K, (T, N))

    # the stacked box and the single box are the same physics, so all four
    # (device x cell shape) combinations must land on the same bits
    scans = {}
    for tag, cell in (("stacked", stacked), ("one", one)):
        cpu, gpu = _agree_exactly(pos, st, cell, K)
        scans[(tag, "cpu")] = tuple(tuple(r) for r in cpu["scan"])
        scans[(tag, "gpu")] = tuple(tuple(r) for r in gpu["scan"])
    assert len(set(scans.values())) == 1, scans

    # and the collapse is visible in sloc_gpu itself: handed the stacked box it must
    # produce exactly what the single box produces, which only the diagonal fast path
    # does -- the fractional round-trip differs in its last bits.
    from entrovamp.entropy import sloc_gpu
    j_stacked, r_stacked = sloc_gpu.s_loc_joints_gpu(pos, st, stacked, K, [4])
    j_one, r_one = sloc_gpu.s_loc_joints_gpu(pos, st, one, K, [4])
    assert r_stacked == r_one
    assert np.array_equal(j_stacked[4], j_one[4])


@requires_cuda
def test_gpu_on_an_exactly_tied_lattice_only_matches_the_distances():
    """The documented limit of the GPU/CPU equivalence, asserted rather than implied.

    `topk` breaks ties by ascending index and numpy's introselect does not, so a
    perfect lattice -- every neighbour shell exactly degenerate -- is the one case
    where the two pick DIFFERENT members of a tied shell and S_loc differs. What
    still holds, and what the docstring now claims, is the weaker property: the
    distance matrix and the sorted vector of the m_max nearest distances are
    bit-identical. This test exists so the strong claim cannot come back.
    """
    import torch

    from entrovamp.geometry import mic_frac

    a, n, K = 4.0, 4, 2
    lat = np.array([[x, y, z] for x in range(n) for y in range(n)
                    for z in range(n)], float) * a
    N = len(lat)
    H = np.diag([a * n] * 3)
    m_max = 48

    d = mic_frac(lat[:, None, :] - lat[None, :, :], H, np.linalg.inv(H))
    dd = np.einsum("ijk,ijk->ij", d, d)
    np.fill_diagonal(dd, np.inf)

    P = torch.as_tensor(lat, dtype=torch.float64, device="cuda")
    dg = P[:, None, :] - P[None, :, :]
    L = torch.as_tensor(np.diag(H).copy(), dtype=torch.float64, device="cuda")
    dg = dg - L * torch.round(dg / L)
    ddg = (dg * dg).sum(-1).masked_fill(
        torch.eye(N, dtype=torch.bool, device="cuda"), float("inf"))
    assert torch.equal(torch.as_tensor(dd, device="cuda"), ddg)

    vals_gpu = torch.topk(ddg, m_max, dim=-1, largest=False, sorted=True)[0].cpu().numpy()
    nn = np.argpartition(dd, m_max, axis=1)[:, :m_max]
    order = np.argsort(np.take_along_axis(dd, nn, axis=1), axis=1)
    vals_cpu = np.take_along_axis(dd, np.take_along_axis(nn, order, axis=1), axis=1)
    assert np.array_equal(vals_cpu, vals_gpu)

    # and the neighbour SETS do differ here, which is why the claim had to soften
    st = np.random.default_rng(0).integers(0, K, (4, N))
    pos = np.broadcast_to(lat, (4, N, 3)).copy()
    cpu, gpu = _agree_exactly(pos, st, H, K)
    assert [tuple(r) for r in cpu["scan"]] != [tuple(r) for r in gpu["scan"]]


def test_requesting_cuda_without_a_device_is_an_error_not_a_silent_fallback(monkeypatch):
    """device="cuda" must fail loudly; only "auto" may fall back.

    Monkeypatched rather than skipped on a CUDA machine: a skip here would mean the
    error path is never exercised on the machine that actually runs the suite.
    """
    from entrovamp.entropy import sloc_gpu
    from entrovamp.entropy.conditional import s_loc_sitefree

    monkeypatch.setattr(sloc_gpu, "available", lambda: False)
    rng = np.random.default_rng(0)
    pos, st = rng.random((10, 8, 3)) * 5, rng.integers(0, 2, (10, 8))
    with pytest.raises(RuntimeError, match="no CUDA device"):
        s_loc_sitefree(pos, st, np.diag([5.0] * 3), 2, 2, device="cuda")
    # "auto" on the same machine falls back to the CPU scan and still returns
    out = s_loc_sitefree(pos, st, np.diag([5.0] * 3), 2, 2, device="auto")
    assert "scan" in out


@requires_cuda
def test_gpu_scan_matches_the_cpu_scan_on_the_real_tiny_encode_cache():
    """The GPU scan, on published data rather than on a synthetic field.

    Every other GPU test here builds its own array. That left a standing gap: the
    shapes and the geometry a REAL encode cache produces -- 182 frames x 216 Ag,
    K = 4, and a per-frame (T, 3, 3) cell carrying a 1.4e-14 residual tilt from the
    dump's own tilt factors -- had never been driven through `device="cuda"`. The
    residual tilt is the interesting part: it is far too small to matter physically
    and far too large to be zero, so it takes the triclinic branch of the minimum
    image on both devices and any disagreement about which branch to take shows up
    as a different neighbour ranking.

    Needs no scratch and no download: `data/tiny` is committed.
    """
    from pathlib import Path

    from entrovamp.data import EncodeCache
    from entrovamp.entropy.conditional import s_loc_sitefree, sloc_scan_grid

    tiny = Path(__file__).resolve().parents[2] / "data" / "tiny" / "agi_hcp_400K"
    cache = EncodeCache(tiny)                       # absolute: no data root needed
    assert (cache.K, cache.n_frames, cache.element) == (4, 182, "Ag")
    pos, st, cell = cache.positions, cache.states, cache.cell
    assert cell.shape == (182, 3, 3), "the pipeline's real cell shape"
    off_diagonal = np.abs(cell - np.diag(np.diagonal(cell[0])))
    assert 0.0 < off_diagonal.max() < 1e-12, (
        f"expected a tiny residual tilt, got {off_diagonal.max()}")

    grid = sloc_scan_grid(st.shape[1])
    cpu = s_loc_sitefree(pos, st, cell, cache.K, grid[0], m_grid=grid, stride=1)
    gpu = s_loc_sitefree(pos, st, cell, cache.K, grid[0], m_grid=grid, stride=1,
                         device="cuda")
    assert [tuple(r) for r in cpu["scan"]] == [tuple(r) for r in gpu["scan"]]
    assert cpu["S_loc_nats"] == gpu["S_loc_nats"]
    assert cpu["r_scan_max"] == gpu["r_scan_max"]


# ---------------------------------------------------------------------------
# The spec supplies m and the decision window; the config still wins.
# ---------------------------------------------------------------------------

def _spec(tmp_path, phases, **top):
    """A system.yaml on disk, loaded, so the YAML schema is exercised too."""
    import yaml

    from entrovamp.spec import SystemSpec
    path = tmp_path / "system.yaml"
    path.write_text(yaml.safe_dump(
        {"name": "T", "data_root": "d", "phases": phases, **top}))
    return SystemSpec.from_yaml(path)


def _run_cache(tmp_path, name, states, pos, cell, K):
    """One encode cache + positions npz, the layout `EncodeCache` expects."""
    run = tmp_path / name
    run.mkdir()
    np.savez(run / "probs.npz",
             **{"probs__Ag": np.eye(K, dtype=np.float32)[states],
                "traj_lengths": np.array([len(states)]),
                "element_symbols": np.array(["Ag"]),
                "n_per_e_keys": np.array(["Ag"]),
                "n_per_e_values": np.array([states.shape[1]])})
    np.savez(run / "traj.npz", positions=pos.astype(np.float32),
             cells=np.broadcast_to(cell, (len(pos), 3, 3)).astype(np.float32),
             atomic_numbers=np.full(states.shape[1], 47))
    return {"run_dir": str(run), "traj_file": str(run / "traj.npz"),
            "element": "Ag"}


def test_the_spec_supplies_the_m_a_config_no_longer_repeats(tmp_path):
    """The point of the whole change: a config that says nothing about m still
    quotes S_loc at the crystallographic first shell, because system.yaml says what
    that shell is. Before, 118 config entries had to repeat it.
    """
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    cfg = _run_cache(tmp_path, "run", states, pos, cell, K)
    spec = _spec(tmp_path, {"hcp": {"files": ["h.dump"],
                                    "first_shell_cn": {"Ag": 3}}})

    rep = run_entropy({**cfg, "sieve_frames": 112}, spec=spec, phase="hcp")
    assert rep["regime"] == "non-exchangeable", "else no m is read at all"
    assert rep["m"] == 3 and rep["m_source"] == "spec"
    assert 3 in [row["m"] for row in rep["m_scan"]], "the given m is in the table"
    # and it is the same number a config-borne m produces -- one code path, not two
    explicit = run_entropy({**cfg, "sieve_frames": 112, "m": 3})
    assert explicit["S_loc"] == rep["S_loc"] and explicit["m_source"] == "config"


def test_a_config_m_overrides_the_spec_and_an_explicit_null_falls_back_to_it(
        tmp_path):
    """An override is what a sensitivity scan needs, so a config m wins. `m: null`
    states no m, which no longer means anything of its own (there is no scan
    minimum to ask for), so the spec's first shell applies."""
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    cfg = _run_cache(tmp_path, "run", states, pos, cell, K)
    spec = _spec(tmp_path, {"hcp": {"files": ["h.dump"],
                                    "first_shell_cn": {"Ag": 3}}})

    given = run_entropy({**cfg, "sieve_frames": 112, "m": 2}, spec=spec, phase="hcp")
    assert given["m"] == 2 and given["m_source"] == "config"

    null = run_entropy({**cfg, "sieve_frames": 112, "m": None},
                       spec=spec, phase="hcp")
    assert null["m"] == 3 and null["m_source"] == "spec"


def test_a_non_exchangeable_element_the_spec_states_no_shell_for_is_refused(tmp_path):
    """A liquid has no first shell, and the spec says so by staying silent. That
    must NOT become `m = 0` or any other m chosen here: if the sieve calls such a
    field non-exchangeable, S_config needs an m nobody gave, and the run says how
    to give one instead of quoting a number at a convention nobody chose."""
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    cfg = _run_cache(tmp_path, "run", states, pos, cell, K)
    spec = _spec(tmp_path, {"liquid": {"files": ["l.dump"]}})   # no first_shell_cn

    with pytest.raises(ValueError, match="non-exchangeable") as err:
        run_entropy({**cfg, "sieve_frames": 112}, spec=spec, phase="liquid")
    assert "`m:" in str(err.value) and "first_shell_cn" in str(err.value)
    # giving it either way runs
    assert run_entropy({**cfg, "sieve_frames": 112, "m": 2}, spec=spec,
                       phase="liquid")["m_source"] == "config"


def test_m_scan_false_evaluates_the_given_m_alone_with_the_same_number(tmp_path):
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    cfg = {**_run_cache(tmp_path, "run", states, pos, cell, K), "sieve_frames": 112,
           "m": 3}
    full = run_entropy(cfg)
    alone = run_entropy({**cfg, "m_scan": False})
    assert len(full["m_scan"]) > 1
    assert alone["m_scan"] == [row for row in full["m_scan"] if row["m"] == 3]
    for key in ("S_pool", "S_atom", "sieve_ratio", "S_loc", "mm", "S_config",
                "estimator", "regime"):
        assert alone[key] == full[key], key
    with pytest.raises(ValueError, match="m_scan must be true or false"):
        run_entropy({**cfg, "m_scan": "no"})
    # a config m is validated before the cache is read
    with pytest.raises(ValueError, match="m must be a neighbour count"):
        run_entropy({**cfg, "m": True})


def test_the_spec_supplies_the_decision_window_and_either_config_key_overrides_it(
        tmp_path):
    """`sieve_frames` on the system is the campaign's split, shared by every phase.

    A config that names EITHER `sieve_frames` or `sieve_frac` keeps its own window:
    letting the spec's exact count sit beside a config's fraction would leave the
    fraction unread while the config plainly states it, which is the failure mode
    that made this a bug worth fixing rather than a preference.
    """
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    cfg = _run_cache(tmp_path, "run", states, pos, cell, K)
    spec = _spec(tmp_path, {"hcp": {"files": ["h.dump"],
                                    "first_shell_cn": {"Ag": 3}}},
                 sieve_frames=112)

    from_spec = run_entropy(dict(cfg), spec=spec, phase="hcp")
    assert from_spec["sieve_frames"] == 112
    assert from_spec["sieve_window"] == "separate"

    assert run_entropy({**cfg, "sieve_frames": 200},
                       spec=spec, phase="hcp")["sieve_frames"] == 200
    # a fraction in the config is honoured AS a fraction: 0.28 * 400 = 112 here by
    # coincidence, so use one that cannot be confused with the spec's count
    frac = run_entropy({**cfg, "sieve_frac": 0.5}, spec=spec, phase="hcp")
    assert frac["sieve_frames"] == 200, "the config's fraction, not the spec's 112"


def test_a_phase_level_window_beats_the_system_one(tmp_path):
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    # a spec without first_shell_cn: the field is non-exchangeable, so the config
    # gives the m
    cfg = {**_run_cache(tmp_path, "run", states, pos, cell, K), "m": 2}
    spec = _spec(tmp_path,
                 {"a": {"files": ["a.dump"]},
                  "b": {"files": ["b.dump"], "sieve_frames": 150}},
                 sieve_frames=112)
    assert run_entropy(dict(cfg), spec=spec, phase="a")["sieve_frames"] == 112
    assert run_entropy(dict(cfg), spec=spec, phase="b")["sieve_frames"] == 150


def test_a_spec_without_a_phase_is_refused_rather_than_ignored(tmp_path):
    """Silently ignoring the spec would give the pre-change behaviour -- the scan
    minimum and a verdict made on the report window -- from a call that looks like
    it asked for the published convention."""
    from entrovamp.entropy.pipeline import spec_defaults

    spec = _spec(tmp_path, {"hcp": {"files": ["h.dump"]}}, sieve_frames=112)
    with pytest.raises(ValueError, match="without a phase"):
        spec_defaults(spec, None, "Ag")
    assert spec_defaults(None, None, "Ag") == {}


def test_the_spec_supplies_the_report_window_and_either_config_key_overrides_it(
        tmp_path):
    """The REPORT window followed the decision window into the spec, same mechanism.

    It is the window every quoted number comes from, and it is per system: one
    campaign quotes the last 70% of its frames, another the last 30%, a third
    everything after an absolute cut. A config naming EITHER `start_frac` or
    `skip_frames` keeps its own window and the spec's OTHER parameterisation is
    dropped with it -- because `select_window` lets an absolute cut win, so a spec
    `skip_frames` left beside a config `start_frac` would ignore the config.
    """
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    # a spec without first_shell_cn: the field is non-exchangeable, so the config
    # gives the m
    cfg = {**_run_cache(tmp_path, "run", states, pos, cell, K), "m": 2}
    frac = _spec(tmp_path, {"hcp": {"files": ["h.dump"],
                                    "first_shell_cn": {"Ag": 3}}},
                 sieve_frames=112, start_frac=0.7)

    from_spec = run_entropy(dict(cfg), spec=frac, phase="hcp")
    assert from_spec["window"] == [280, 400, 1], "0.7 of 400 frames dropped"

    # the config's own fraction wins
    assert run_entropy({**cfg, "start_frac": 0.5}, spec=frac,
                       phase="hcp")["window"] == [200, 400, 1]
    # and so does the config's absolute cut, against a spec that states a fraction
    assert run_entropy({**cfg, "skip_frames": 100}, spec=frac,
                       phase="hcp")["window"] == [100, 400, 1]

    # the other direction: a spec stating an absolute cut, overridden by a config
    # FRACTION. This is the case that silently failed before the pair was dropped
    # together -- skip_frames wins in select_window, so the config's 0.5 would have
    # been unread.
    abs_dir = tmp_path / "abs"
    abs_dir.mkdir()
    absolute = _spec(abs_dir, {"hcp": {"files": ["h.dump"]}},
                     sieve_frames=112, skip_frames=40)
    assert run_entropy(dict(cfg), spec=absolute, phase="hcp")["window"] == [40, 400, 1]
    assert run_entropy({**cfg, "start_frac": 0.5}, spec=absolute,
                       phase="hcp")["window"] == [200, 400, 1]


def test_a_phase_level_report_window_beats_the_system_one(tmp_path):
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    # a spec without first_shell_cn: the field is non-exchangeable, so the config
    # gives the m
    cfg = {**_run_cache(tmp_path, "run", states, pos, cell, K), "m": 2}
    spec = _spec(tmp_path,
                 {"a": {"files": ["a.dump"]},
                  "b": {"files": ["b.dump"], "skip_frames": 300}},
                 sieve_frames=112, start_frac=0.25)
    assert run_entropy(dict(cfg), spec=spec, phase="a")["window"] == [100, 400, 1]
    assert run_entropy(dict(cfg), spec=spec, phase="b")["window"] == [300, 400, 1]


def test_a_spec_with_no_report_window_leaves_select_windows_own_default(tmp_path):
    """Unlike the decision window, "unset" here is not fatal: the report window has a
    method-level default (drop the leading 30%) because it is a window and not a
    verdict. What must not happen is the spec's silence turning into no window at
    all, or into the decision window's frames."""
    from entrovamp.entropy.pipeline import run_entropy

    pos, states, cell, K = _field(n_frames=400, n_atoms=6, K=2, seed=5)
    # a spec without first_shell_cn: the field is non-exchangeable, so the config
    # gives the m
    cfg = {**_run_cache(tmp_path, "run", states, pos, cell, K), "m": 2}
    spec = _spec(tmp_path, {"hcp": {"files": ["h.dump"]}}, sieve_frames=112)
    assert run_entropy(dict(cfg), spec=spec, phase="hcp")["window"] == [120, 400, 1]
