"""entrovamp.cv.metad and entrovamp.cv.deck on a bare clone: PLUMED's conventions, pinned.

The engine is checked against `plumed driver` in tests/unit/test_cv_metad_vs_plumed.py; this
file pins each convention that comparison relies on, on synthetic input, so a bare
clone (no PLUMED binary) still catches a regression in any of them:

* no hill on the FIRST update, then one at every step % PACE == 0;
* exactly one update per step, consecutive steps;
* COLVAR's metad.bias is the bias BEFORE that step's deposit;
* the HILLS height column is the deposited height x gamma/(gamma-1);
* k_B is PLUMED's own (0.0083144621 kJ/mol/K over its eV unit), not the package's;
* the stretched Gaussian is exactly zero for (ds/sigma)^2/2 >= 6.25;
* the parser refuses what the engine would silently ignore;
* autograd of the total bias is its finite difference.

The six decks the driver comparison runs (three GNN decks written from the
experiment's deck configs, the three latent mlp64 decks committed under
tests/fixtures/es_decks/) and the seeded random walk of their CVs are defined here and
imported by the driver test.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from entrovamp.constants import KB_EV
from entrovamp.cv import metad as metad_module
from entrovamp.cv.deck import DeckError, parse_deck
from entrovamp.cv.metad import PLUMED_KB_EV, MetaD, read_hills

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "es_decks"

#: deck id -> experiment deck config (written by entrovamp.cv.write_plumed[_path], as
#: `entrovamp.cli deck` does) or committed fixture (the latent campaign's decks).
DECK_CONFIGS = {
    "gnn_halpha": "experiments/es_agi/configs/deck_halpha.yaml",
    "gnn_path_hcp": "experiments/es_agi/configs/deck_path_hcp.yaml",
    "gnn_path_cubic": "experiments/es_agi/configs/deck_path_cubic.yaml",
}
DECK_FIXTURES = {
    "latent_halpha": "plumed_agi_mh1_halpha_ml380mlp64.dat",
    "latent_path_hcp": "plumed_agi_mh1_path_hcp_ml380mlp64.dat",
    "latent_path_cubic": "plumed_agi_mh1_path_cubic_ml380mlp64.dat",
}
DECK_IDS = list(DECK_CONFIGS) + list(DECK_FIXTURES)

#: Where a walk starts when no COMBINE's PARAMETERS fix it (the path decks start at the
#: PARAMETERS of the biased COMBINE, i.e. at their alpha anchor). GNN h_alpha: the same
#: alpha anchor as the GNN path decks' PARAMETERS; latent h_alpha: the latent path_hcp
#: deck's PARAMETERS.
WALK_START = {
    "gnn_halpha": {"s_alpha": 0.150212, "s_hcp": 7.184423},
    "latent_halpha": {"s_alpha": 0.406303, "s_hcp": 7.026294},
}
DT = 0.001


def write_deck(deck_id: str, dest: Path) -> Path:
    """The deck `deck_id` as a file in `dest` (its PLUMED name)."""
    from entrovamp.cv import write_plumed, write_plumed_path
    dest.mkdir(parents=True, exist_ok=True)
    if deck_id in DECK_FIXTURES:
        out = dest / DECK_FIXTURES[deck_id]
        out.write_bytes((FIXTURES / DECK_FIXTURES[deck_id]).read_bytes())
        return out
    cfg = yaml.safe_load((REPO / DECK_CONFIGS[deck_id]).read_text())
    if cfg.get("kind") == "path":       # the path numbers are computed by the deck route
        from entrovamp import cli
        spec, _cal = cli._path_deck(cfg, REPO / DECK_CONFIGS[deck_id])
        return Path(write_plumed_path(spec, dest / Path(cfg["out"]).name))
    return Path(write_plumed(dict(cfg["plumed"]), dest / Path(cfg["out"]).name))


def walk_start(deck_id: str, spec) -> dict[str, float]:
    if deck_id in WALK_START:
        return dict(WALK_START[deck_id])
    c = spec.combines[spec.metad.arg]
    return dict(zip(c.args, c.params))


def walk(spec, start: dict[str, float], n_steps: int, seed: int = 0):
    """(input names, (n_steps, n_inputs) array): a seeded random walk of the deck's inputs.

    Ported from the authors' research code (``_walk``): the metad CV moves by
    about SIGMA per step; the random steps are projected so they leave each wall's
    argument fixed, which instead gets a slow sinusoidal sweep to 1.5 |AT| (orthogonal
    to the metad CV) so both walls are hit; a gridded deck's metad CV is folded back
    (mirror) into GRID_MIN..GRID_MAX minus 10 SIGMA, since PLUMED aborts off its grid.
    Changed: the start is an argument, the grid bounds come from the parsed deck.
    """
    names = list(spec.inputs)
    grad = {n: np.eye(len(names))[i] for i, n in enumerate(names)}
    for lab, c in spec.combines.items():
        assert all(p == 1 for p in c.powers)
        grad[lab] = sum(k * grad[a] for a, k in zip(c.args, c.coeffs))
    gm = grad[spec.metad.arg]
    rng = np.random.default_rng(seed)
    x0 = np.array([start[n] for n in names])
    steps = rng.normal(0.0, spec.metad.sigma / np.linalg.norm(gm), (n_steps, len(names)))
    steps[0] = 0.0
    sweep = {}
    for arg in sorted({w.arg for w in spec.walls}):
        g = grad[arg] - (grad[arg] @ gm) / (gm @ gm) * gm
        sweep[arg] = g / (g @ grad[arg])
        steps -= np.outer(steps @ grad[arg], sweep[arg])
    x = x0[None] + np.cumsum(steps, axis=0)
    t = np.arange(n_steps)
    for arg, v in sweep.items():
        amp = 1.5 * max(abs(w.at) for w in spec.walls if w.arg == arg)
        x += np.outer(amp * np.sin(2 * np.pi * t / 1000.0), v)
    if spec.metad.grid:
        lo = spec.metad.grid_min + 10 * spec.metad.sigma
        hi = spec.metad.grid_max - 10 * spec.metad.sigma
        p = (x - x0) @ gm
        c = spec.combines.get(spec.metad.arg)
        p0 = (sum(k * (x0[names.index(a)] - q) for a, k, q in zip(c.args, c.coeffs, c.params))
              if c is not None else x0[names.index(spec.metad.arg)])
        r = np.mod(p + p0 - lo, 2 * (hi - lo))
        folded = lo + np.where(r <= hi - lo, r, 2 * (hi - lo) - r)
        x += np.outer(folded - (p + p0), gm / (gm @ gm))
    return names, x


# ------------------------------------------------------------------ synthetic decks
UNITS = "UNITS LENGTH=A ENERGY=eV TIME=ps\n"


def _deck(tmp_path, pace=25, height=0.0327, sigma=0.0079591, biasfactor=100, temp=380,
          stride=1, extra="", name="deck.dat"):
    """One CV `x`, well-tempered METAD on it, PRINT every `stride` steps."""
    p = tmp_path / name
    p.write_text(UNITS + "x: METATOMIC MODEL=cv.pt\n" + extra
                 + f"metad: METAD ARG=x PACE={pace} HEIGHT={height} SIGMA={sigma} "
                   f"BIASFACTOR={biasfactor} TEMP={temp} FILE=HILLS\n"
                 + f"PRINT ARG=x,metad.bias FILE=COLVAR STRIDE={stride} FMT=%22.16f\n")
    return parse_deck(str(p))


def _cv(v, grad=False):
    return {"x": torch.tensor(float(v), dtype=torch.float64, requires_grad=grad)}


def _rows(path):
    return [ln.split() for ln in Path(path).read_text().splitlines()
            if ln.strip() and not ln.startswith("#")]


# ------------------------------------------------------------------ conventions
def test_committed_no_hill_on_the_first_update_then_every_pace(tmp_path):
    spec = _deck(tmp_path)
    md = MetaD(spec, dt_ps=DT, workdir=str(tmp_path))
    xs = 0.15 + 0.001 * np.arange(101)
    for step in range(101):
        md.update(step, md.values(_cv(xs[step])))
    md.close()
    centers, sigma, heights = md.hills
    assert md.n_hills == 4                                   # 25, 50, 75, 100; not 0
    np.testing.assert_array_equal(centers.numpy(), xs[[25, 50, 75, 100]])
    assert sigma == spec.metad.sigma and heights.shape == (4,)
    t, c, _, _, _ = read_hills(tmp_path / "HILLS")
    np.testing.assert_allclose(t, [0.025, 0.05, 0.075, 0.1], rtol=0, atol=1e-15)
    np.testing.assert_allclose(c, xs[[25, 50, 75, 100]], rtol=1e-15)   # %23.16g: 16 digits
    # a first call ON a pace multiple deposits nothing either (PLUMED's isFirstStep_)
    md = MetaD(spec, dt_ps=DT)
    for step in range(25, 101):
        md.update(step, md.values(_cv(xs[step])))
    assert md.n_hills == 3
    np.testing.assert_array_equal(md.hills[0].numpy(), xs[[50, 75, 100]])


def test_committed_a_skipped_or_repeated_step_raises(tmp_path):
    md = MetaD(_deck(tmp_path), dt_ps=DT, workdir=str(tmp_path))
    for step in range(76):
        md.update(step, md.values(_cv(0.15 + 0.001 * step)))
    assert md.n_hills == 3
    for bad in (75, 74, 77, 0):
        with pytest.raises(ValueError, match="step"):
            md.update(bad, md.values(_cv(0.2)))
    assert md.n_hills == 3
    md.update(76, md.values(_cv(0.2)))
    md.close()
    assert len(_rows(tmp_path / "HILLS")) == 3
    assert len(_rows(tmp_path / "COLVAR")) == 77


def test_committed_the_bias_is_printed_before_the_deposit(tmp_path):
    spec = _deck(tmp_path, pace=5)
    md = MetaD(spec, dt_ps=DT, workdir=str(tmp_path))
    xs = [0.150, 0.151, 0.149, 0.150, 0.152, 0.153, 0.154, 0.151, 0.150, 0.152, 0.155, 0.156]
    printed = []
    for step, x in enumerate(xs):
        vals = md.values(_cv(x))
        printed.append(float(vals["metad.bias"]))
        md.update(step, vals)
    md.close()
    col = np.array([[float(v) for v in r] for r in _rows(tmp_path / "COLVAR")])
    np.testing.assert_array_equal(col[:, 2], np.array([float(f"{v:22.16f}") for v in printed]))
    # step 5 deposits the first hill: ITS row still reads the empty bias
    assert col[5, 2] == 0.0 and col[6, 2] > 0.0
    a, b = metad_module.STRETCH_A, metad_module.STRETCH_B
    h1 = spec.metad.height
    kern = lambda d: max(a * math.exp(-0.5 * (d / spec.metad.sigma) ** 2) + b, 0.0)
    assert printed[6] == pytest.approx(h1 * kern(xs[6] - xs[5]), rel=1e-14)
    # step 10's hill is tempered by exactly the bias its row printed
    kbt = PLUMED_KB_EV * spec.metad.temp
    h2 = h1 * math.exp(-printed[10] / (kbt * (spec.metad.biasfactor - 1)))
    _, c, _, h, _ = read_hills(tmp_path / "HILLS")
    np.testing.assert_array_equal(c, [xs[5], xs[10]])
    assert h[1] == pytest.approx(h2, rel=1e-14)


def test_committed_hills_height_column_is_height_times_gamma_over_gamma_minus_one(tmp_path):
    """HEIGHT=0.0327, BIASFACTOR=100: the first row of the archived HILLS of
    es380_agi_halpha_s20 reads 0.03303030303030303 = 0.0327 x 100/99."""
    spec = _deck(tmp_path)
    md = MetaD(spec, dt_ps=DT, workdir=str(tmp_path))
    for step in range(26):
        md.update(step, md.values(_cv(0.143597469972468)))
    md.close()
    lines = (tmp_path / "HILLS").read_text().splitlines()
    assert lines[:3] == ["#! FIELDS time x sigma_x height biasf",
                         "#! SET multivariate false",
                         "#! SET kerneltype stretched-gaussian"]
    row = lines[3].split()
    assert row[3] == "0.03303030303030303" and row[4] == "100"
    t, _, s, h, bf = read_hills(tmp_path / "HILLS")
    assert h[0] == pytest.approx(0.0327, rel=1e-15) and bf[0] == 100.0
    assert float(md.hills[2][0]) == pytest.approx(0.0327, rel=1e-15)
    assert s[0] == 0.0079591 and t[0] == 0.025


def test_committed_the_engine_uses_plumeds_boltzmann_constant(tmp_path, monkeypatch):
    """PLUMED 2.10: kBoltzmann 0.0083144621 kJ/mol/K over its eV, 96.48530749925792 kJ/mol.
    The package's KB_EV differs at 1.93e-7 relative; planted in the engine, it moves the
    200th well-tempered hill beyond HILLS_RTOL = 1e-9."""
    assert PLUMED_KB_EV == 0.0083144621 / 96.48530749925792 == 8.617334924349956e-05
    assert PLUMED_KB_EV != KB_EV
    spec = _deck(tmp_path, pace=1)
    rng = np.random.default_rng(3)
    xs = 0.15 + np.cumsum(rng.normal(0.0, spec.metad.sigma, 201))

    def heights():
        md = MetaD(spec, dt_ps=DT)
        for step in range(201):
            md.update(step, md.values(_cv(xs[step])))
        assert md.n_hills == 200
        return md.hills[2].numpy()

    ours = heights()
    monkeypatch.setattr(metad_module, "PLUMED_KB_EV", KB_EV)
    planted = heights()
    assert ours[0] == planted[0] == spec.metad.height       # V = 0: k_B does not enter
    assert abs(planted[199] / ours[199] - 1.0) > 1e-9


def test_committed_the_kernel_is_zero_beyond_6_25(tmp_path):
    """PLUMED's stretched Gaussian h (A e^-dp2 + B), dp2 = (ds/sigma)^2 / 2, is cut where
    it reaches zero, at dp2 = 6.25 (ds = 3.54 sigma): A = 1/(1-e^-6.25), B = 1 - A.
    PLUMED evaluates a hill only where dp2 < 6.25, so at 6.25 itself the bias is 0, not
    the 2.2e-19 h that A e^-6.25 + B rounds to."""
    a, b = metad_module.STRETCH_A, metad_module.STRETCH_B
    assert a == 1.00193418799744762399 and a + b == pytest.approx(1.0, abs=1e-16)
    assert a == pytest.approx(1.0 / (1.0 - math.exp(-6.25)), rel=1e-15)
    spec = _deck(tmp_path, pace=1)
    sigma, h = spec.metad.sigma, spec.metad.height
    md = MetaD(spec, dt_ps=DT)
    md.update(0, md.values(_cv(0.0)))
    md.update(1, md.values(_cv(0.0)))                   # one hill, at 0, of HEIGHT
    assert md.n_hills == 1 and float(md.metad_bias(torch.tensor(0.0, dtype=torch.float64))) == h
    for dp2 in (6.0, 6.2499):
        s = torch.tensor(sigma * math.sqrt(2 * dp2), dtype=torch.float64)
        v = float(md.metad_bias(s))
        assert v > 0.0 and v == pytest.approx(h * (a * math.exp(-dp2) + b), rel=1e-9)
    for dp2 in (6.2501, 7.0, 50.0):
        s = torch.tensor(sigma * math.sqrt(2 * dp2), dtype=torch.float64, requires_grad=True)
        v = md.metad_bias(s)
        v.backward()
        assert float(v) == 0.0 and float(s.grad) == 0.0
        assert float(md.metad_bias(-s.detach())) == 0.0
    # the boundary itself: with SIGMA = 0.002 this s gives dp2 == 6.25 to the last bit
    # (d^2 / (2 SIGMA^2), as the engine computes it), where a clamp at 0 would leave
    # A e^-6.25 + B = 2.2e-19 of the hill
    md = MetaD(_deck(tmp_path, pace=1, sigma=0.002, name="edge.dat"), dt_ps=DT)
    md.update(0, md.values(_cv(0.0)))
    md.update(1, md.values(_cv(0.0)))
    s = 0.007071067811865475
    assert s * s * (0.5 / (0.002 * 0.002)) == 6.25 and a * math.exp(-6.25) + b > 0.0
    assert float(md.metad_bias(torch.tensor(s, dtype=torch.float64))) == 0.0
    below = math.nextafter(math.nextafter(s, 0.0), 0.0)
    assert float(md.metad_bias(torch.tensor(below, dtype=torch.float64))) > 0.0


def test_committed_parse_deck_refuses_an_unknown_action(tmp_path):
    p = tmp_path / "bad.dat"
    good = ("s_alpha: METATOMIC MODEL=x.pt\n"
            "metad: METAD ARG=s_alpha PACE=25 HEIGHT=0.03 SIGMA=0.01 BIASFACTOR=10 TEMP=380\n"
            "PRINT ARG=s_alpha,metad.bias FILE=COLVAR STRIDE=1\n")
    p.write_text(UNITS + "s_alpha: METATOMIC MODEL=x.pt\nd: DISTANCE ATOMS=1,2\n")
    with pytest.raises(DeckError, match="DISTANCE"):
        parse_deck(str(p))
    # a keyword the engine would silently ignore
    p.write_text(UNITS + "s_alpha: METATOMIC MODEL=x.pt\n"
                 "metad: METAD ARG=s_alpha PACE=25 HEIGHT=0.03 SIGMA=0.01 ADAPTIVE=DIFF\n")
    with pytest.raises(DeckError, match="ADAPTIVE"):
        parse_deck(str(p))
    # not well-tempered
    p.write_text(UNITS + good.replace(" BIASFACTOR=10", ""))
    with pytest.raises(DeckError, match="well-tempered"):
        parse_deck(str(p))
    # PLUMED's default units are kJ/mol and nm
    p.write_text(good)
    with pytest.raises(DeckError, match="UNITS"):
        parse_deck(str(p))
    p.write_text(UNITS.replace("eV", "kj/mol") + good)
    with pytest.raises(DeckError, match="eV"):
        parse_deck(str(p))
    # multi-line actions, an undefined ARG
    p.write_text(UNITS + "s_alpha: METATOMIC ...\n MODEL=x.pt\n...\n" + good)
    with pytest.raises(DeckError, match="multi-line"):
        parse_deck(str(p))
    p.write_text(UNITS + good.replace("ARG=s_alpha PACE", "ARG=s_beta PACE"))
    with pytest.raises(DeckError, match="s_beta"):
        parse_deck(str(p))
    p.write_text(UNITS + good)
    spec = parse_deck(str(p))
    assert spec.metad.grid is False and spec.metad.file == "HILLS"
    p.write_text(UNITS + good.replace("TEMP=380", "TEMP=380 GRID_MIN=-1 GRID_MAX=2 GRID_BIN=300"))
    spec = parse_deck(str(p))
    assert spec.metad.grid is True and (spec.metad.grid_min, spec.metad.grid_max) == (-1.0, 2.0)


@pytest.mark.parametrize("deck_id", DECK_IDS)
def test_committed_the_gradient_matches_finite_difference(deck_id, tmp_path):
    """autograd of total_bias (metad + walls, through the COMBINEs) w.r.t. each input CV
    == the central finite difference, on every deck the driver test runs."""
    spec = parse_deck(str(write_deck(deck_id, tmp_path)))
    names, x = walk(spec, walk_start(deck_id, spec), 600, seed=1)
    md = MetaD(spec, dt_ps=DT)
    for step in range(600):                          # tensors straight into update()
        md.update(step, md.values({n: torch.tensor(x[step, j], dtype=torch.float64)
                                   for j, n in enumerate(names)}))
    assert md.n_hills == 23
    checked = 0
    for step in (300, 450, 599):
        cv = {n: torch.tensor(x[step, j], dtype=torch.float64, requires_grad=True)
              for j, n in enumerate(names)}
        bias = md.total_bias(md.values(cv))
        bias.backward()
        for n in names:
            h = 1e-4 * spec.metad.sigma      # truncation ~ h^2/sigma^2: 1e-8 of the slope
            base = {k: v.detach() for k, v in cv.items()}
            vp = md.total_bias(md.values({**base, n: base[n] + h}))
            vm = md.total_bias(md.values({**base, n: base[n] - h}))
            fd = float(vp - vm) / (2 * h)
            g = 0.0 if cv[n].grad is None else float(cv[n].grad)
            assert abs(g - fd) <= 1e-6 * max(1.0, abs(fd)), (step, n, g, fd)
            checked += fd != 0.0
    assert checked > 0


# ------------------------------------------------------------------ engine plumbing
def test_committed_hills_in_reloads_the_same_bias_and_restart_appends(tmp_path):
    """A HILLS file read back gives the same V(s); restarting into the same file appends
    to it (one header), a fresh start elsewhere writes only a header."""
    spec = _deck(tmp_path, pace=25)
    xs = 0.15 + np.cumsum(np.random.default_rng(2).normal(0.0, spec.metad.sigma, 1001))
    a = MetaD(spec, dt_ps=DT, workdir=str(tmp_path))
    for step in range(1001):
        a.update(step, a.values(_cv(xs[step])))
    a.close()
    hills = tmp_path / "HILLS"
    other = tmp_path / "other"
    other.mkdir()
    b = MetaD(spec, dt_ps=DT, workdir=str(other), hills_in=str(hills))
    c = MetaD(spec, dt_ps=DT, workdir=str(tmp_path), hills_in=str(hills))
    assert a.n_hills == b.n_hills == c.n_hills == 40
    s = torch.linspace(float(xs.min()) - 0.05, float(xs.max()) + 0.05, 301, dtype=torch.float64)
    va = torch.stack([a.metad_bias(v) for v in s])
    vb = torch.stack([b.metad_bias(v) for v in s])
    assert float(va.max()) > 0.1 and float((va - vb).abs().max()) < 1e-14
    vals = c.values(_cv(xs[1000]))
    for step in range(1025, 1051):                   # first call (1025) deposits nothing
        c.update(step, vals)
    b.close()
    c.close()
    lines = hills.read_text().splitlines()
    assert sum(ln.startswith("#! FIELDS") for ln in lines) == 1
    assert len([ln for ln in lines if not ln.startswith("#")]) == 41
    assert (other / "HILLS").read_text().count("\n") == 3


def test_committed_existing_outputs_are_backed_up_like_plumed(tmp_path):
    spec = _deck(tmp_path)
    (tmp_path / "HILLS").write_text("old hills 0\n")
    (tmp_path / "COLVAR").write_text("old colvar 0\n")
    (tmp_path / "bck.0.HILLS").write_text("older hills\n")
    md = MetaD(spec, dt_ps=DT, workdir=str(tmp_path))
    md.update(0, md.values(_cv(0.15)))
    md.close()
    assert (tmp_path / "bck.0.HILLS").read_text() == "older hills\n"
    assert (tmp_path / "bck.1.HILLS").read_text() == "old hills 0\n"
    assert (tmp_path / "bck.0.COLVAR").read_text() == "old colvar 0\n"
    assert (tmp_path / "HILLS").read_text().startswith("#! FIELDS time x")
    MetaD(spec, dt_ps=DT, workdir=str(tmp_path)).close()
    assert (tmp_path / "bck.2.HILLS").read_text().startswith("#! FIELDS")


def test_committed_without_a_workdir_nothing_is_written(tmp_path, monkeypatch):
    spec = _deck(tmp_path)
    monkeypatch.chdir(tmp_path)
    before = sorted(p.name for p in tmp_path.iterdir())
    md = MetaD(spec, dt_ps=DT)
    for step in range(51):
        md.update(step, md.values(_cv(0.15)))
    md.close()
    assert md.n_hills == 2 and sorted(p.name for p in tmp_path.iterdir()) == before


def test_committed_backward_after_a_deposit_gives_the_pre_deposit_force(tmp_path):
    """update() may run before backward on a deposit step: the graph keeps the pre-deposit
    hills, so the force is that of the bias that was printed."""
    md = MetaD(_deck(tmp_path), dt_ps=DT)
    for step in range(50):
        md.update(step, md.values(_cv(0.15 + 0.002 * (step % 7))))
    assert md.n_hills == 1
    cv = _cv(0.152, grad=True)
    vals = md.values(cv)
    g_ref, = torch.autograd.grad(md.total_bias(vals), cv["x"], retain_graph=True)
    md.update(50, vals)
    assert md.n_hills == 2
    md.total_bias(vals).backward()
    assert float(g_ref) != 0.0 and float(cv["x"].grad) == float(g_ref)
    cv2 = _cv(0.152, grad=True)
    vals2 = md.values(cv2)
    md._append(torch.zeros(5000, dtype=torch.float64), torch.zeros(5000, dtype=torch.float64))
    md.total_bias(vals2).backward()
    assert float(cv2["x"].grad) != 0.0


def test_committed_walls_and_combine_are_plumeds(tmp_path):
    """COMBINE sum_i c_i (x_i - p_i)^n_i; UPPER_WALLS kappa ((x - at + offset)/eps)^exp when
    positive, LOWER_WALLS kappa ((x - at - offset)/eps)^exp when negative."""
    p = tmp_path / "w.dat"
    p.write_text(UNITS + "a: METATOMIC MODEL=x.pt\nb: METATOMIC MODEL=y.pt\n"
                 "c: COMBINE ARG=a,b COEFFICIENTS=2,-0.5 PARAMETERS=1,3 POWERS=1,2 PERIODIC=NO\n"
                 "uw: UPPER_WALLS ARG=c AT=0.5 KAPPA=10 EXP=3 EPS=2 OFFSET=0.1\n"
                 "lw: LOWER_WALLS ARG=c AT=-0.5 KAPPA=20 EXP=2 EPS=1 OFFSET=0.2\n"
                 "metad: METAD ARG=c PACE=2 HEIGHT=0.1 SIGMA=0.05 BIASFACTOR=10 TEMP=300\n"
                 "PRINT ARG=a,b,c,metad.bias,uw.bias,lw.bias STRIDE=1\n")
    spec = parse_deck(str(p))
    md = MetaD(spec, dt_ps=DT)
    for a, b in ((1.6, 3.0), (0.7, 3.5), (1.2, 2.0)):
        v = md.values({"a": torch.tensor(a, dtype=torch.float64),
                       "b": torch.tensor(b, dtype=torch.float64)})
        c = 2 * (a - 1) - 0.5 * (b - 3) ** 2
        assert float(v["c"]) == pytest.approx(c, rel=1e-15, abs=1e-15)
        up = (c - 0.5 + 0.1) / 2
        lo = (c + 0.5 - 0.2) / 1
        assert float(v["uw.bias"]) == pytest.approx(10 * up ** 3 if up > 0 else 0.0, abs=1e-15)
        assert float(v["lw.bias"]) == pytest.approx(20 * lo ** 2 if lo < 0 else 0.0, abs=1e-15)
        assert float(md.total_bias(v)) == float(v["metad.bias"] + v["uw.bias"] + v["lw.bias"])
