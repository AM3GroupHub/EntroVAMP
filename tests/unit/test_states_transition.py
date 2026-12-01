"""The soft transition matrix, its lag scan, and the eigenvalue rule that picks K.

The paper chooses the number of states K of each element by training models with K
and K + 1 states and scanning the eigenvalues of the soft transition matrix T(tau)
against the lag tau: a model is OVER-SPLIT when its smallest eigenvalue lambda_K
falls below -0.02 at some tau <= 10 ps, and K is the largest trained value that is
not. What these tests pin:

* the estimator is the source's, number for number (row-stochastic, clipped, the
  1e-8 ridge), and on a known Markov chain it recovers lambda ** tau;
* eigenvalue rows are sorted DESCENDING, so lambda_K is the last column, and the
  rule refuses input that is not ordered that way;
* the rule looks only at tau <= tmax, and the published Li3PS4 K table follows
  from it (bare clone, from tests/golden/kselect_lps_mft.json);
* ``diagnose`` reports a lag scan only when its config asks for one.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from entrovamp.data import EncodeCache
from entrovamp.diagnose import format_diagnosis, run_diagnose
from entrovamp.paths import data_root
from entrovamp.spec import SystemSpec
from entrovamp.states import transition
from entrovamp.states.transition import (hard_transition_matrix, is_oversplit,
                                         lag_scan, log_lags, min_eig_upto, select_K,
                                         soft_transition_matrix, spectral_gaps)

GOLDEN = json.loads((Path(__file__).parent.parent / "golden" / "kselect_lps_mft.json").read_text())
TINY = Path(__file__).resolve().parents[2] / "data" / "tiny" / "agi_hcp_400K"

#: The source's lag grid for a 5 ns, 833334-frame trajectory, copied from the lags
#: array of every archived eigenvalue file (32 log-spaced lags, 30 frames to T // 4).
ARCHIVED_LAGS = [30, 40, 53, 71, 94, 125, 166, 221, 294, 391, 520, 692, 921, 1225, 1629,
                 2168, 2883, 3836, 5102, 6787, 9028, 12009, 15975, 21250, 28268, 37602,
                 50019, 66537, 88509, 117736, 156615, 208333]


def _dirichlet(shape, K, seed=0):
    return np.random.default_rng(seed).dirichlet(np.ones(K), size=shape)


# ------------------------------------------------------------------ the estimator
def test_soft_matrix_is_row_stochastic_and_matches_the_formula():
    probs = _dirichlet((200, 5), 3)
    lag = 4
    T = soft_transition_matrix(probs, lag)
    assert T.shape == (3, 3)
    assert np.all(T >= 0)
    np.testing.assert_allclose(T.sum(axis=1), 1.0, atol=1e-12)

    P_t = probs[:-lag].reshape(-1, 3)
    P_tlag = probs[lag:].reshape(-1, 3)
    ref = np.linalg.solve(P_t.T @ P_t + 1e-8 * np.eye(3), P_t.T @ P_tlag)
    ref = np.clip(ref, 0.0, None)
    ref /= ref.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(T, ref, rtol=0, atol=1e-12)


def test_soft_matrix_clips_a_negative_entry_and_renormalises():
    """A soft trajectory (1, 0) -> (0.5, 0.5) -> (0, 1), lag 1: two pairs, so with the
    ridge negligible G^-1 M = P_t^-1 P_{t+1}, worked out by hand:

        P_t^-1 = [[1, 0], [-1, 2]],  P_{t+1} = [[0.5, 0.5], [0, 1]]
        G^-1 M = [[0.5, 0.5], [-0.5, 1.5]]       (eigenvalues 1, 1)

    The negative entry is set to zero, [0, 1.5], and the row renormalised, [0, 1]:
    T = [[0.5, 0.5], [0, 1]], eigenvalues 1 and 0.5, as the paper's construction says
    (negative entries to zero, rows renormalised)."""
    probs = np.array([[1.0, 0.0], [0.5, 0.5], [0.0, 1.0]])
    P_t, P_tlag = probs[:-1], probs[1:]
    raw = np.linalg.solve(P_t.T @ P_t, P_t.T @ P_tlag)
    np.testing.assert_allclose(raw, [[0.5, 0.5], [-0.5, 1.5]], atol=1e-12)
    T = soft_transition_matrix(probs, 1)
    np.testing.assert_allclose(T, [[0.5, 0.5], [0.0, 1.0]], atol=1e-6)
    assert np.all(T >= 0)
    np.testing.assert_allclose(T.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(lag_scan(probs, [1])[0], [1.0, 0.5], atol=1e-6)
    # pooled atoms: the same chain as one atom of a (T, 1, K) array
    np.testing.assert_allclose(soft_transition_matrix(probs[:, None, :], 1), T,
                               atol=1e-12)


def test_soft_matrix_accepts_pooled_two_dimensional_input():
    """(T, K) is one chain; (T, 1, K) is the same chain with one atom."""
    probs = _dirichlet((300,), 4, seed=1)
    np.testing.assert_array_equal(soft_transition_matrix(probs, 3),
                                  soft_transition_matrix(probs[:, None, :], 3))


def test_soft_matrix_with_an_empty_state_is_finite():
    """A state nobody occupies makes the Gram matrix singular but for the ridge; the
    matrix must stay finite and the live rows stochastic."""
    probs = _dirichlet((200, 4), 3, seed=2)
    probs = np.concatenate([probs, np.zeros((200, 4, 1))], axis=-1)
    T = soft_transition_matrix(probs, 2)
    assert np.all(np.isfinite(T))
    np.testing.assert_allclose(T[:3].sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_array_equal(T[3], 0.0)


def test_hard_matrix_counts_transitions():
    labels = np.array([0, 0, 1, 1, 0, 2, 2, 0])
    # lag-1 pairs: 00 01 11 10 02 22 20
    counts = np.array([[1, 1, 1],
                       [1, 1, 0],
                       [1, 0, 1]], dtype=float)
    np.testing.assert_array_equal(hard_transition_matrix(labels, 1),
                                  counts / counts.sum(axis=1, keepdims=True))
    # K larger than the labels seen: the unvisited row stays zero, not NaN
    T4 = hard_transition_matrix(labels, 1, K=4)
    assert T4.shape == (4, 4) and np.all(T4[3] == 0) and np.all(T4[:, 3] == 0)
    # (T, N) pools the atoms: two copies of the sequence count every pair twice
    np.testing.assert_array_equal(hard_transition_matrix(np.stack([labels, labels], 1), 1),
                                  hard_transition_matrix(labels, 1))


def test_soft_and_hard_matrices_refuse_a_lag_outside_the_trajectory():
    probs = _dirichlet((10, 2), 2)
    for lag in (0, 10, 11):
        with pytest.raises(ValueError, match="lag"):
            soft_transition_matrix(probs, lag)
        with pytest.raises(ValueError, match="lag"):
            hard_transition_matrix(np.zeros((10, 2), dtype=int), lag)


# ------------------------------------------------------------------ the lag scan
def test_lag_scan_of_a_two_state_markov_chain_recovers_lambda_to_the_tau():
    """T = [[0.95, 0.05], [0.05, 0.95]] has eigenvalues 1 and 0.9, and T(tau) = T ** tau,
    so the second eigenvalue of the scan must follow 0.9 ** tau."""
    rng = np.random.default_rng(3)
    n_frames, n_chains = 20000, 20
    lab = np.zeros((n_frames, n_chains), dtype=int)
    lab[0] = rng.integers(0, 2, n_chains)
    flips = rng.random((n_frames, n_chains)) < 0.05
    for t in range(1, n_frames):
        lab[t] = lab[t - 1] ^ flips[t]
    probs = np.eye(2)[lab]
    lags = (1, 2, 5, 10)
    eig = lag_scan(probs, lags)
    assert eig.shape == (4, 2)
    np.testing.assert_allclose(eig[:, 0], 1.0, atol=1e-9)
    for row, lag in zip(eig, lags):
        assert abs(row[1] - 0.9 ** lag) < 0.02, (lag, row[1])


def test_lag_scan_rows_are_sorted_descending():
    eig = lag_scan(_dirichlet((400, 3), 4, seed=4), (1, 3, 9))
    assert np.all(np.diff(eig, axis=1) <= 0)


def test_lag_scan_refuses_a_lag_longer_than_the_trajectory():
    with pytest.raises(ValueError, match="lag"):
        lag_scan(_dirichlet((50, 2), 3), (1, 10, 50))


def test_log_lags_is_the_sources_grid():
    """32 log-spaced integer lags from the training lag to a quarter of the trajectory,
    rounded and de-duplicated; this is the grid stored in every archived file."""
    assert log_lags(30, 833334 // 4).tolist() == ARCHIVED_LAGS
    short = log_lags(1, 10, n=32)          # rounding collides: duplicates are dropped
    assert short.tolist() == sorted(set(short.tolist())) and short[0] == 1 and short[-1] == 10


def test_spectral_gaps_are_ratios_of_consecutive_eigenvalues():
    np.testing.assert_allclose(spectral_gaps(np.array([1.0, 0.5, 0.25, -0.1])),
                               [2.0, 2.0, -2.5])


# ------------------------------------------------------------------ the rule
def _eig(*lam_K, K=3):
    """Rows (1, 0.5, ..., lam_K): only the last column matters to the rule."""
    return np.array([[1.0] + [0.5] * (K - 2) + [x] for x in lam_K])


def test_is_oversplit_uses_only_lags_up_to_tmax():
    lags_ps = np.array([5.0, 50.0])
    assert is_oversplit(lags_ps, _eig(-0.03, 0.2))
    assert not is_oversplit(lags_ps, _eig(0.2, -0.03))     # same dip, beyond 10 ps
    assert not is_oversplit(lags_ps, _eig(-0.019, 0.2))    # above -0.02
    assert is_oversplit(lags_ps, _eig(-0.019, 0.2), thresh=-0.01)
    assert is_oversplit(lags_ps, _eig(0.2, -0.03), tmax_ps=60.0)


def test_min_eig_upto_reads_lambda_K_up_to_tmax_and_its_lag():
    lags_ps = np.array([1.0, 5.0, 10.0, 20.0])
    eig = np.array([[1.0, 0.3], [1.0, -0.1], [1.0, -0.1], [1.0, -0.5]])
    assert min_eig_upto(lags_ps, eig) == (-0.1, 5.0)          # first lag on a tie
    assert min_eig_upto(lags_ps, eig, tmax_ps=2.0) == (0.3, 1.0)
    assert min_eig_upto(lags_ps, eig, tmax_ps=np.inf) == (-0.5, 20.0)
    assert "min_eig_upto" in transition.__all__
    with pytest.raises(ValueError, match="tmax"):
        min_eig_upto(lags_ps, eig, tmax_ps=0.5)
    with pytest.raises(ValueError, match="descending"):
        min_eig_upto(lags_ps, eig[:, ::-1])


def test_the_threshold_and_tmax_boundaries():
    """lambda_K exactly at the tolerance is not over-split (the test is strict: below
    -0.02), one ulp under it is; a lag exactly at tmax_ps is read (tmax is
    inclusive)."""
    lags_ps = np.array([5.0, 50.0])
    assert not is_oversplit(lags_ps, _eig(-0.02, 0.2))
    assert is_oversplit(lags_ps, _eig(np.nextafter(-0.02, -1.0), 0.2))
    at_tmax = np.array([1.0, 10.0])
    assert is_oversplit(at_tmax, _eig(0.3, -0.5))
    assert min_eig_upto(at_tmax, _eig(0.3, -0.5)) == (-0.5, 10.0)
    assert not is_oversplit(at_tmax, _eig(0.3, -0.5), tmax_ps=np.nextafter(10.0, 0.0))


def test_is_oversplit_refuses_rows_that_are_not_descending():
    """lambda_K is read as the LAST column, which is the smallest only if each row is
    sorted descending, as lag_scan returns it."""
    with pytest.raises(ValueError, match="descending"):
        is_oversplit(np.array([1.0]), np.array([[-0.5, 1.0, 0.3]]))


def test_is_oversplit_refuses_a_scan_with_no_lag_up_to_tmax():
    with pytest.raises(ValueError, match="tmax"):
        is_oversplit(np.array([20.0, 40.0]), _eig(-0.5, -0.5))


def _clean(K):
    return np.array([1.0, 2.0]), _eig(0.3, 0.1, K=K)


def _split(K):
    return np.array([1.0, 2.0]), _eig(-0.4, 0.1, K=K)


def test_select_K_takes_the_largest_K_that_is_not_oversplit():
    assert select_K({2: _clean(2), 3: _clean(3), 4: _split(4)}) == 3
    assert select_K({4: _clean(4), 5: _split(5)}) == 4
    # the largest clean K wins even when a smaller one is over-split, as in the source
    assert select_K({2: _clean(2), 3: _split(3), 4: _clean(4)}) == 4


def test_select_K_falls_back_to_the_smallest_K_when_all_are_oversplit():
    assert select_K({4: _split(4), 5: _split(5)}) == 4


def test_select_K_refuses_a_mislabelled_candidate():
    with pytest.raises(ValueError, match="K"):
        select_K({3: _clean(4)})


# ------------------------------------------------------------------ the published table
def _golden_scan(r):
    """``(lags_ps, eig)`` for one golden run: two rows (1, ..., 1, min), one at the
    minimum of lambda_K within 10 ps and one at the minimum over the whole scan.

    The rule reads only the minimum of lambda_K over lags <= tmax, so the first row is
    all it needs for the same verdict; the second, often far beyond 10 ps, is there so
    that a rule ignoring ``tmax_ps`` would read it and reach a different one.
    """
    pts = sorted({(r["min_eig_lag_ps"], r["min_eig_upto_10ps"]),
                  (r["min_eig_whole_scan_lag_ps"], r["min_eig_whole_scan"])})
    lags_ps = np.array([lag for lag, _ in pts])
    eig = np.array([[1.0] * (r["K"] - 1) + [lam] for _, lam in pts])
    return lags_ps, eig


def _golden_candidates():
    """{(phase, T): {K: (lags_ps, eig)}} rebuilt from the golden file's per-run minima."""
    out = {}
    for r in GOLDEN["runs"]:
        out.setdefault((r["phase"], r["T"]), {})[r["K"]] = _golden_scan(r)
    return out


#: The published K_Li of Li3PS4 (SI figure on the number of Li states).
def _published(phase, T):
    if phase == "alpha":
        return 4
    if phase == "beta":
        return 2 if T <= 325 else 3 if T <= 450 else 4
    return 2 if T <= 700 else 4


def test_the_published_li3ps4_table_follows_from_the_rule():
    assert (GOLDEN["thresh"], GOLDEN["tmax_ps"], GOLDEN["dt_ps"]) == (-0.02, 10.0, 0.006)
    cands = _golden_candidates()
    temps = list(range(300, 701, 25)) + [750, 800]
    for phase in ("alpha", "beta", "gamma"):
        for T in temps:
            assert (phase, T) in cands, (phase, T)
            # the golden file keeps only each run's minima, rows (1, ..., 1, min):
            # no eigenvalue row at the training lag, so the gap cannot be read and the
            # table is the sign rule's (gap_max=None)
            got = select_K(cands[(phase, T)], gap_max=None)
            assert got == _published(phase, T), (phase, T, got)
            assert GOLDEN["selected_K"][phase][str(T)] == got
    assert len(GOLDEN["runs"]) == 154 and len(cands) == 3 * len(temps)
    for r in GOLDEN["runs"]:
        assert is_oversplit(*_golden_scan(r)) == r["oversplit"], r["run"]
        assert r["min_eig_lag_ps"] <= 10.0
        assert r["min_eig_whole_scan"] <= r["min_eig_upto_10ps"]

    # alpha 400 K, K_Li = 4: lambda_4 dips to -0.037 near 700 ps, a decayed eigenvalue's
    # noise. The 10 ps cut is what keeps it from counting as over-split.
    (r,) = [r for r in GOLDEN["runs"] if (r["phase"], r["T"], r["K"]) == ("alpha", 400, 4)]
    assert r["run"] == "aLPSf_400K_persite_alpha_KLi4_lag30_seed42_20260913_225633"
    assert round(r["min_eig_whole_scan"], 3) == -0.037
    assert 650.0 < r["min_eig_whole_scan_lag_ps"] < 750.0
    assert not r["oversplit"] and not is_oversplit(*_golden_scan(r))
    assert is_oversplit(*_golden_scan(r), tmax_ps=np.inf)


def test_the_quoted_beta_300K_minimum_is_the_archived_one():
    """The SI quotes beta 300 K, K_Li = 3: lambda_3 reaches -0.522 at 0.32 ps."""
    (r,) = [r for r in GOLDEN["runs"]
            if (r["phase"], r["T"], r["K"]) == ("beta", 300, 3)]
    assert round(r["min_eig_upto_10ps"], 3) == -0.522
    assert round(r["min_eig_lag_ps"], 2) == 0.32
    assert r["oversplit"]


# ------------------------------------------------------------------ diagnose
def _tiny_config(**extra):
    return {"run_dir": str(TINY), "element": "Ag", "start_frac": 0.0,
            "sieve_frames": 100, **extra}


def test_diagnose_reports_a_lag_scan_when_asked():
    block = {"lag_min": 1, "lag_max": None, "n": 8}
    rep = run_diagnose(_tiny_config(lag_scan=block, dt_ps=0.01))
    scan = rep["lag_scan"]
    assert set(scan) == {"lags_frames", "lags_ps", "eig", "min_eig", "min_eig_lag_ps",
                         "oversplit", "thresh", "tmax_ps", "spectral_gaps",
                         "n_trajectories", "dense_upto_frames", "n_lags_upto_tmax",
                         "n_lags_below_thresh", "dense_upto_frames_effective"}
    n = rep["n_frames_cached"]
    expected_lags = log_lags(1, n // 4, n=8)
    assert scan["lags_frames"] == expected_lags.tolist()
    assert scan["dense_upto_frames"] is None
    assert scan["n_lags_upto_tmax"] == int((expected_lags * 0.01 <= 10.0).sum())
    np.testing.assert_allclose(scan["lags_ps"], expected_lags * 0.01)
    probs = EncodeCache(TINY, element="Ag").probabilities
    eig = lag_scan(probs, expected_lags)
    np.testing.assert_allclose(scan["eig"], eig, rtol=0, atol=1e-12)
    assert (scan["thresh"], scan["tmax_ps"]) == (-0.02, 10.0)
    within = expected_lags * 0.01 <= 10.0
    assert scan["min_eig"] == pytest.approx(eig[within, -1].min())
    assert scan["oversplit"] == is_oversplit(expected_lags * 0.01, eig)
    # the gaps at the first scanned lag are reported, for reading only
    np.testing.assert_allclose(scan["spectral_gaps"], spectral_gaps(eig[0]), rtol=1e-12)
    assert len(scan["spectral_gaps"]) == rep["K"] - 1
    json.dumps(rep)                                    # the report is written as JSON
    text = format_diagnosis(rep)
    assert "lag scan" in text
    assert f"spectral gaps lambda_k/lambda_k+1 at {scan['lags_ps'][0]:.3g} ps" in text
    # eigenvalue ratios are for reading; the decisive spectral_gap check reads timescales
    assert "(eigenvalue ratios, for reading; the spectral_gap check reads timescale " \
           "ratios, below)" in text and "not part of the rule" not in text

    # the frame spacing falls back to the spec's timestep (10 fs = 0.01 ps)
    spec = SystemSpec.from_dict({"name": "tiny", "data_root": ".", "timestep_fs": 10,
                                 "phases": {"hcp": {"files": ["x.dump"]}}})
    via_spec = run_diagnose(_tiny_config(lag_scan=block), spec=spec, phase="hcp")
    assert via_spec["lag_scan"]["lags_ps"] == scan["lags_ps"]

    # and the rule's two numbers are the block's to move
    moved = run_diagnose(_tiny_config(lag_scan={**block, "thresh": 2.0, "tmax_ps": 0.05},
                                      dt_ps=0.01))["lag_scan"]
    assert moved["oversplit"] is True and moved["tmax_ps"] == 0.05


def test_diagnose_lag_scan_needs_a_frame_spacing():
    with pytest.raises(ValueError, match="dt_ps"):
        run_diagnose(_tiny_config(lag_scan={"lag_min": 1}))


@pytest.mark.parametrize("block", [{"n": 8}, {"lag_max": None}, True])
def test_diagnose_lag_scan_needs_its_shortest_lag(block):
    """No default: a lag in frames is one campaign's training lag, and at another
    frame spacing a default would start the scan too late and report "not
    over-split" without a word."""
    with pytest.raises(ValueError, match=r"lag_min.*shortest lag.*frames.*data\.lag"):
        run_diagnose(_tiny_config(lag_scan=block, dt_ps=0.01))


def test_diagnose_lag_scan_refuses_a_key_it_does_not_read():
    """``threshold``/``tmax`` for ``thresh``/``tmax_ps`` used to run on the defaults."""
    with pytest.raises(ValueError, match=r"'threshold'.*'lag_min', 'lag_max', 'n', "
                                         r"'thresh', 'tmax_ps'"):
        run_diagnose(_tiny_config(lag_scan={"lag_min": 1, "threshold": -0.5,
                                            "tmax": 1.0}, dt_ps=0.01))


def test_diagnose_lag_scan_refuses_a_dt_ps_the_spec_contradicts():
    spec = SystemSpec.from_dict({"name": "tiny", "data_root": ".", "timestep_fs": 10,
                                 "phases": {"hcp": {"files": ["x.dump"]}}})
    block = {"lag_min": 1, "n": 4}
    with pytest.raises(ValueError, match=r"dt_ps = 0\.02 disagrees.*timestep_fs = 10"):
        run_diagnose(_tiny_config(lag_scan=block, dt_ps=0.02), spec=spec, phase="hcp")
    agree = run_diagnose(_tiny_config(lag_scan=block, dt_ps=0.01), spec=spec, phase="hcp")
    assert agree["lag_scan"]["lags_ps"][0] == pytest.approx(0.01)


def _two_trajectory_cache(tmp_path):
    """The tiny cache with its 182 frames recorded as two trajectories."""
    import shutil
    run = tmp_path / "two"
    run.mkdir()
    shutil.copy(TINY / "traj.npz", run / "traj.npz")
    with np.load(TINY / "probs.npz") as z:
        arrays = {k: z[k] for k in z.files}
    arrays["traj_lengths"] = np.array([100, 82])
    np.savez(run / "probs.npz", **arrays)
    return run


def test_diagnose_lag_scan_warns_when_lagged_pairs_cross_trajectories(tmp_path):
    block = {"lag_min": 1, "n": 4}
    one = run_diagnose(_tiny_config(lag_scan=block, dt_ps=0.01))
    assert one["lag_scan"]["n_trajectories"] == 1
    run = _two_trajectory_cache(tmp_path)
    with pytest.warns(UserWarning, match="2 trajectories"):
        two = run_diagnose({**_tiny_config(lag_scan=block, dt_ps=0.01),
                            "run_dir": str(run)})
    assert two["lag_scan"]["n_trajectories"] == 2
    # the scan itself is unchanged: the warning reports, it does not re-segment
    assert two["lag_scan"]["eig"] == one["lag_scan"]["eig"]


def test_persistence_leaves_out_pairs_that_cross_a_trajectory_boundary(tmp_path):
    """stay@lag pairs frame t with t + lag; with two trajectories end to end, a pair
    whose frames lie in different trajectories is not one lag of one run, so it is
    left out (and counted), where the lag scan only warns."""
    from entrovamp.data import EncodeCache

    run = _two_trajectory_cache(tmp_path)
    lag = 5
    with pytest.warns(UserWarning, match="2 trajectories"):
        rep = run_diagnose({**_tiny_config(lag_scan={"lag_min": lag, "n": 4},
                                           dt_ps=0.01), "run_dir": str(run)})
    pers = rep["states"]["persistence"]
    labels = EncodeCache(run, element="Ag").states            # frames 0..181, start 0
    a = np.concatenate([labels[0:100 - lag], labels[100:182 - lag]])
    b = np.concatenate([labels[lag:100], labels[100 + lag:182]])
    a, b = a.reshape(-1), b.reshape(-1)
    for k in range(rep["K"]):
        n = (a == k).sum()
        want = None if n == 0 else ((a == k) & (b == k)).sum() / n
        assert pers["values"][k] == (None if want is None else pytest.approx(want))
    assert pers["n_trajectories"] == 2
    assert pers["pairs_across_trajectories_left_out"] == lag
    one = run_diagnose(_tiny_config(lag_scan={"lag_min": lag, "n": 4}, dt_ps=0.01))
    assert one["states"]["persistence"]["pairs_across_trajectories_left_out"] == 0


#: The report fields that differ between two runs of the same diagnosis: the local
#: time the report was written, to the second.
VOLATILE_PROVENANCE = ("date",)


def _without_volatile(rep: dict) -> dict:
    prov = {k: v for k, v in rep["provenance"].items() if k not in VOLATILE_PROVENANCE}
    return {**rep, "provenance": prov}


def test_diagnose_without_the_block_is_unchanged(monkeypatch):
    import entrovamp.diagnose as diagnose

    # two runs a second apart must still compare equal: give every report its own date
    real, calls = diagnose._provenance, []

    def ticking():
        calls.append(None)
        return {**real(), "date": f"2026-11-15T12:00:{len(calls):02d}+08:00"}
    monkeypatch.setattr(diagnose, "_provenance", ticking)
    rep = run_diagnose(_tiny_config())
    assert "lag_scan" not in rep
    assert "lag scan" not in format_diagnosis(rep)
    again = run_diagnose(_tiny_config(lag_scan=None))
    assert rep["provenance"]["date"] != again["provenance"]["date"]
    assert _without_volatile(rep) == _without_volatile(again)
    assert set(rep["provenance"]) - set(VOLATILE_PROVENANCE) == {
        "package", "version", "git_commit", "dirty"}
