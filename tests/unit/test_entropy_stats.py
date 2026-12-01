"""Statistical primitives and convergence certificates.

Ported from the authors' research code; only the import lines changed."""
import numpy as np

from entrovamp.entropy import stats as gates
from entrovamp.entropy.stats import good_turing_mm, good_turing_mm_runs


def test_H_of_uniform():
    assert abs(gates.H_of(np.array([5., 5., 5., 5.])) - np.log(4)) < 1e-12


def test_H_of_empty_and_delta():
    assert gates.H_of(np.array([0., 0.])) == 0.0
    assert gates.H_of(np.array([7., 0.])) == 0.0


def test_good_turing_mm():
    # 3 singletons out of 10 samples -> mm = 0.3
    assert abs(gates.good_turing_mm(np.array([7., 1., 1., 1.])) - 0.3) < 1e-12


def test_miller_madow():
    c = np.array([5., 5.])
    expect = gates.H_of(c) + (2 - 1) / (2 * 10)
    assert abs(gates.miller_madow_H(c) - expect) < 1e-12


def test_windows():
    a, b = gates.window_halves(10)
    assert list(a) == [0, 1, 2, 3, 4] and list(b) == [5, 6, 7, 8, 9]
    qs = gates.window_quarters(8)
    assert [list(q) for q in qs] == [[0, 1], [2, 3], [4, 5], [6, 7]]


def test_cond_H_deterministic_and_independent():
    rng = np.random.default_rng(0)
    s0 = rng.integers(0, 3, 3000)
    # deterministic: env == s0 -> H(s0|env) = 0
    h, mm = gates.cond_H(s0.copy(), s0, np.ones_like(s0, bool))
    assert h < 1e-9
    # independent env -> H(s0|env) ~ H(s0)
    env = rng.integers(0, 4, 3000)
    h2, _ = gates.cond_H(env, s0, np.ones_like(s0, bool))
    assert abs(h2 - gates.H_of(np.bincount(s0).astype(float))) < 0.02


def test_cond_H_full_range_s0_locks_16_alphabet():
    # s0 spans the full coded range 0..15; a multiplier < 16 in the joint
    # coding would collide joint cells and shift H, so this locks the
    # 16-alphabet coding that s0 in {0,1,2} alone cannot exercise.
    rng = np.random.default_rng(0)
    s0 = rng.integers(0, 16, 20000)
    ones = np.ones_like(s0, bool)
    # Case A: env deterministic function of s0 -> H(s0|env) = 0
    h, _ = gates.cond_H(s0.copy(), s0, ones)
    assert h < 1e-9
    # Case B: env independent of s0 -> H(s0|env) ~ H(s0)
    env = rng.integers(0, 7, 20000)
    h2, _ = gates.cond_H(env, s0, ones)
    assert abs(h2 - gates.H_of(np.bincount(s0).astype(float))) < 0.05


def test_tau_state_frames_iid_vs_persistent():
    rng = np.random.default_rng(1)
    iid = rng.integers(0, 2, (2000, 8)).astype(np.int8)
    assert gates.tau_state_frames(iid) <= 2.0
    slow = np.repeat(rng.integers(0, 2, (20, 8)), 100, axis=0).astype(np.int8)
    assert gates.tau_state_frames(slow) > 20


def test_runs_collapse_matches_tau_subsample():
    """A frozen config copied tau times must give the run-collapsed mm equal to
    the tau-subsampled naive mm, and far above the naive-every-frame value."""
    rng = np.random.default_rng(0)
    N, tau, n_cfg = 200, 50, 20
    base_env = rng.integers(0, 5000, N)
    base_s = rng.integers(0, 4, N)
    cols = []
    for k in range(n_cfg):
        env = (base_env + k) % 5000
        s = (base_s + k) % 4
        code = env.astype(np.int64) * 16 + s
        cols += [code] * tau
    joint = np.stack(cols)                      # (T, N)
    naive_every = good_turing_mm(np.bincount(joint.ravel()).astype(float))
    tau_sub = good_turing_mm(np.bincount(joint[::tau].ravel()).astype(float))
    runs = good_turing_mm_runs(joint)
    assert naive_every < 0.01                    # collapses to ~0
    assert abs(runs - tau_sub) < 1e-9            # recovers the decorrelated value
    assert runs > 0.5                            # and it is large


def test_runs_does_not_fold_distinct_atoms():
    """Two different atoms sharing a code are two observations, not one."""
    # 1 frame, 4 atoms, all the same code -> 4 observations of one code -> mm 0
    joint = np.array([[7, 7, 7, 7]])
    assert good_turing_mm_runs(joint) == 0.0
    # 1 frame, 4 atoms, all distinct codes -> 4 singletons -> mm 1
    joint = np.array([[1, 2, 3, 4]])
    assert good_turing_mm_runs(joint) == 1.0


def test_runs_respects_mask():
    joint = np.array([[5, 5], [5, 9]])
    ok = np.array([[True, False], [True, False]])
    # column 0: run [5,5] -> one obs of code 5; column 1 masked out entirely
    # collapsed sample = [5] -> one singleton -> mm 1.0
    assert good_turing_mm_runs(joint, ok) == 1.0
