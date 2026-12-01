import numpy as np

from entrovamp.entropy.conditional import s_loc_sitefree, m_from_r


def _grid_positions(n=6, a=3.0, T=200, jitter=0.05, seed=0):
    """sc lattice, small thermal jitter, held fixed across frames."""
    g = np.arange(n) * a
    x, y, z = np.meshgrid(g, g, g, indexing="ij")
    ref = np.stack([x, y, z], -1).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    pos = ref[None] + rng.normal(0, jitter, (T, len(ref), 3))
    Lv = np.array([n * a] * 3.0 if False else [n * a] * 3, float)
    return pos, Lv, len(ref)


def test_frozen_state_gives_zero_entropy():
    """A frozen config whose state is fixed by POSITION (phase-separated) makes
    the neighbourhood determine the centre state -> H ~ 0. (A spatially random
    frozen config would NOT: random states do not correlate with neighbours.)"""
    pos, Lv, N = _grid_positions()
    ref = pos[0]
    # left half of the box in x -> state 0, right half -> state 3; each atom is
    # surrounded by its own region, so the neighbour count-vector fixes its state.
    # Snap to the nearest lattice site (a=3.0) before thresholding: the cutoff
    # Lv[0]/2 sits exactly on a lattice plane, so using the raw jittered
    # x-coordinate randomly mislabels about half of that boundary layer and
    # leaves H ~ 0.13 nats instead of 0.
    snapped_x = np.round(ref[:, 0] / 3.0) * 3.0
    structured = (snapped_x < Lv[0] / 2).astype(int) * 3
    states = np.broadcast_to(structured, (pos.shape[0], N)).copy()
    out = s_loc_sitefree(pos, states, Lv, K=4, m=6)
    assert out["S_loc_nats"] < 1e-6


def test_iid_states_approach_lnK():
    """No spatial correlation -> conditioning tells you nothing -> H ~ ln K.

    Per-atom conditioning needs adequate per-atom sampling: H(s_i | cv_i) is
    estimated from ONE atom's frames, so a high-cardinality cv (large m) with few
    frames biases the plug-in estimate low. A small neighbourhood (m=2 -> few cv
    cells) and many frames (T=4000, stride 2 -> 2000 samples/atom) keep the
    finite-sample bias well under the tolerance, so the iid value returns to ln K.
    (The old pooled estimator hid this by pooling all atoms into one big table.)"""
    pos, Lv, N = _grid_positions(n=4, T=4000)
    rng = np.random.default_rng(2)
    states = rng.integers(0, 4, (pos.shape[0], N))
    out = s_loc_sitefree(pos, states, Lv, K=4, m=2, stride=2)
    assert abs(out["S_loc_nats"] - np.log(4)) < 0.05


def _s_atom_nats(states, K):
    """Mean per-atom marginal entropy S_atom = (1/N) Σ_i H(s_i), in nats."""
    S = np.asarray(states)
    N = S.shape[1]
    tot = 0.0
    for j in range(N):
        c = np.bincount(S[:, j], minlength=K).astype(float)
        p = c[c > 0] / c.sum()
        tot += float(-(p * np.log(p)).sum())
    return tot / N


def test_s_loc_bounded_by_s_atom():
    """S_loc = (1/N) Σ_i H(s_i | cv_i) is per-atom conditioning, so it can only
    LOWER each atom's marginal: S_loc <= S_atom for any data (the whole point of
    the per-atom switch — the pooled estimator could exceed S_atom at cold T)."""
    pos, Lv, N = _grid_positions()
    rng = np.random.default_rng(11)
    K = 4
    states = rng.integers(0, K, (pos.shape[0], N))
    out = s_loc_sitefree(pos, states, Lv, K=K, m=6, stride=2)
    s_atom = _s_atom_nats(states[::2], K)
    assert out["S_loc_nats"] <= s_atom + 1e-9


def test_identity_permutation_invariance():
    """A CONSISTENT relabelling (the same fixed permutation applied to BOTH the
    positions and the states, for every frame) must not change S_loc: atom
    identities are arbitrary labels, and S_loc is a MEAN over per-atom terms, so
    reordering the columns only reorders the summands. (Identity now DELIBERATELY
    conditions each per-atom term — the reversal from the old pooled estimator —
    but a consistent relabelling still leaves the per-atom mean invariant.)"""
    pos, Lv, N = _grid_positions()
    rng = np.random.default_rng(3)
    states = rng.integers(0, 3, (pos.shape[0], N))
    a = s_loc_sitefree(pos, states, Lv, K=3, m=6)["S_loc_nats"]
    perm = rng.permutation(N)
    b = s_loc_sitefree(pos[:, perm], states[:, perm], Lv, K=3, m=6)["S_loc_nats"]
    assert abs(a - b) < 1e-9


def test_scan_is_geometric_and_contains_m():
    pos, Lv, N = _grid_positions()
    states = np.zeros((pos.shape[0], N), int)
    out = s_loc_sitefree(pos, states, Lv, K=2, m=8)
    ms = [row[0] for row in out["scan"]]
    assert 8 in ms                                   # primary present
    assert ms == sorted(set(ms))                     # ascending, unique
    assert len(ms) <= 6 and ms != list(range(1, 9))  # not a 1..m sweep


def test_m_from_r_counts_same_type_neighbours():
    pos, Lv, N = _grid_positions(n=6, a=3.0)
    # first shell of a simple-cubic lattice at r=3.0 has 6 neighbours
    m = m_from_r(pos, Lv, 3.4)
    assert m == 6


def test_planted_majority_rule_drops_S_loc():
    """Design test #3: plant a rule where each centre's state IS the majority
    state among its m nearest same-type neighbours (a majority-vote quench to a
    near-fixed-point, seeded from K spatial slabs so all K states survive with
    ~equal population -> the marginal stays ~ln K). The count-vector then nearly
    determines the centre, so S_loc falls sharply below the unconditioned ln K.
    Contrast test #1, where POSITION (not the neighbour majority) fixes the
    state; here the planted rule is the neighbour majority itself."""
    pos, Lv, N = _grid_positions(n=6, a=3.0, jitter=0.02)
    K, m = 3, 6
    ref = pos[0]
    # m nearest same-type neighbours on the reference frame (all one type here);
    # this is the SAME first-shell set s_loc_sitefree partitions on per frame.
    d = ref[:, None, :] - ref[None, :, :]
    d -= Lv * np.round(d / Lv)
    dd = np.sqrt(np.einsum("ijk,ijk->ij", d, d))
    np.fill_diagonal(dd, np.inf)
    nbr = np.argpartition(dd, m, axis=1)[:, :m]              # (N, m)
    # seed with K contiguous slabs along x (balanced -> marginal ~ ln K)
    xi = np.round(ref[:, 0] / 3.0).astype(int)               # lattice index 0..5
    st = np.minimum(xi // 2, K - 1)
    # majority-vote relaxation: centre <- mode of its m neighbours' states.
    for _ in range(12):
        counts = np.zeros((N, K), int)
        nb = st[nbr]
        for k in range(K):
            counts[:, k] = (nb == k).sum(1)
        st = counts.argmax(1)                                # ties -> lowest idx
    states = np.broadcast_to(st, (pos.shape[0], N)).copy()
    out = s_loc_sitefree(pos, states, Lv, K=K, m=m)
    # every state still present (marginal did not collapse to consensus)
    assert len(np.unique(st)) == K
    # planted local rule -> conditioning nearly determines the centre
    assert out["S_loc_nats"] < 0.5 * np.log(K)
