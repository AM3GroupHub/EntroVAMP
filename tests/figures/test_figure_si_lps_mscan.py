"""figures/si/lps_mscan: the Li3PS4 SI figure on the neighbour scan of Li, drawn from its committed arrays.

Bare clone only (``test_committed_*``): the arrays are S_loc of Li at the eight m and four
temperatures of the package's script; the statements of the SI text on the choice of m
are those of the arrays; the m = 8 column is the value this repository's own Li3PS4
record pins (``experiments/entropy_lps/expected/lps_sconfig.json``), and each drawn model
has the K of the number-of-states figure; every drawn mark is the committed array it
claims to be; the page is the published size and draws without Nimbus Sans or Arial,
saying so once; drawing leaves matplotlib as it found it; the committed arrays are the
pinned ones; no array carries a path.
"""
import hashlib
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
sys.path.insert(0, str(FIGURES / "common"))
import paper  # noqa: E402
import paperstyle as ps  # noqa: E402
import lps_states as ls  # noqa: E402
import lps_timescales_potential as lt  # noqa: E402  (the face rule lps_states uses)

DIR = "si/lps_mscan"
FIGDATA = FIGURES / DIR / "figdata"
PHASES = ("gamma", "beta", "alpha")
M = [2, 4, 6, 8, 10, 12, 16, 24]
TEMPS = [350, 450, 575, 700]
#: the K of each drawn model, (phase, T in K) -> K
K_DRAWN = {("gamma", 350): 2, ("gamma", 450): 2, ("gamma", 575): 2, ("gamma", 700): 2,
           ("beta", 350): 2, ("beta", 450): 3, ("beta", 575): 4, ("beta", 700): 4,
           ("alpha", 350): 4, ("alpha", 450): 4, ("alpha", 575): 4, ("alpha", 700): 4}
#: J/mol per meV per particle: the package's unit factor
J_PER_MEV = 96.48533212
#: the manuscript's MediaBox, pt (pdfinfo): 164 mm x 2.05 in
PAGE_PT = (464.882, 147.6)


@pytest.fixture(scope="module")
def d():
    with np.load(FIGDATA / "si_lps_mscan.npz") as z:
        return {k: z[k] for k in z.files}


def _j(d, p):
    """S_loc of Li in J/(K mol) per Li, as the package's table prints it (3 decimals)."""
    return np.round(d[f"S_loc_meV_per_K_{p}"] * J_PER_MEV, 3)


# ------------------------------------------------------------------ the numbers
def test_committed_the_arrays_are_the_scan_at_four_temperatures(d):
    want = {"m", "temperatures_K"} | {f"S_loc_meV_per_K_{p}" for p in PHASES}
    assert set(d) == want
    np.testing.assert_array_equal(d["m"], M)
    np.testing.assert_array_equal(d["temperatures_K"], TEMPS)
    for p in PHASES:
        s = d[f"S_loc_meV_per_K_{p}"]
        assert s.dtype == np.float64 and s.shape == (4, 8) and (s >= 0).all()
        # the J/(K mol) values of the table, 3 decimals, divided by the package's factor
        np.testing.assert_allclose(s * J_PER_MEV, _j(d, p), rtol=0, atol=1e-12)
    # a few printed values: alpha 350 K at m = 8, beta 350 K at m = 8 and 16
    assert _j(d, "alpha")[0, 3] == 0.733
    assert (_j(d, "beta")[0, 3], _j(d, "beta")[0, 6]) == (0.026, 0.007)
    assert _j(d, "gamma")[3].tolist() == [1.815, 0.747, 0.436, 0.355, 0.543, 4.348, 3.415,
                                          4.308]


def test_committed_the_si_text_on_the_choice_of_m_is_the_arrays(d):
    """Supplemental_Material.tex: in beta "S_loc stays high up to m=6 and drops at m=8";
    "At 350 K it is the minimum in each of the five MD runs of alpha [here: the one run the
    table holds], and in beta and gamma it lies within 0.02 J/mol_Li/K of the minimum"."""
    i8 = M.index(8)
    beta350 = _j(d, "beta")[0]
    assert beta350[:3].min() > 0.19 and beta350[i8] < 0.03
    alpha350 = _j(d, "alpha")[0]
    assert int(np.argmin(alpha350)) == i8 and np.count_nonzero(alpha350 == alpha350.min()) == 1
    for p in ("beta", "gamma"):
        row = _j(d, p)[0]
        assert row[i8] - row.min() <= 0.02, p
    # measured: beta 0.019 (minimum 0.007 at m = 16), gamma 0 (every m 0.003)
    assert round(beta350[i8] - beta350.min(), 3) == 0.019 and M[int(np.argmin(beta350))] == 16
    assert set(_j(d, "gamma")[0]) == {0.003}


def test_committed_m8_is_the_value_this_repositorys_record_pins(d):
    """The m = 8 column of every drawn row equals the Li3PS4 record's reference value and
    this repository's own value rounded to 3 decimals, with the same K; and each drawn
    model's K (K_DRAWN) is the K the number-of-states figure draws."""
    rec = json.loads((REPO / "experiments" / "entropy_lps" / "expected" / "lps_sconfig.json")
                     .read_text())
    i8 = M.index(8)
    with np.load(FIGURES / "si" / "lps_nstates" / "figdata" / "si_lps_nstates.npz") as z:
        k_drawn = {(p, int(t)): int(z[f"K_Li_{p}"][i]) for p in PHASES
                   for i, t in enumerate(z["temperatures_K"])}
    for p in PHASES:
        for j, t in enumerate(TEMPS):
            ref = rec["reference"]["points"][f"{p}/Li/{t}"]
            ours = rec["ours"]["points"][f"{p}/Li/{t}"]
            v = _j(d, p)[j, i8]
            assert v == ref["S_loc_m8"] == round(ours["S_loc"], 3), (p, t)
            assert K_DRAWN[(p, t)] == ref["K"] == ours["K"] == k_drawn[(p, t)], (p, t)


# ------------------------------------------------------------------ the page
def _load():
    return paper.load(DIR)


def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, (gid, found)
    return found[0]


def test_committed_the_page_is_the_published_size_and_draws_without_its_fonts(
        tmp_path, monkeypatch, capsys):
    """Without Nimbus Sans and without Arial the page is drawn in DejaVu Sans, keeps the
    published MediaBox and its one REFERENCE file, and says so once on stderr."""
    PdfReader = ps.figures_extra("pypdf", "this test").PdfReader
    monkeypatch.delenv(ps.FONT_DIR_VARIABLE, raising=False)
    monkeypatch.setattr(ps, "arial_available", lambda: False)
    monkeypatch.setattr(ps, "_SAID", set())
    monkeypatch.setattr(lt, "nimbus_available", lambda: False)
    mod = _load()
    (pdf,) = mod.draw(tmp_path)
    mod.draw(tmp_path / "again")
    assert [pdf.name] == list(mod.REFERENCE) == ["si_lps_mscan.pdf"]
    assert mod.REFERENCE[pdf.name] == "SI/SI_LPS_mscan.pdf"
    (page,) = PdfReader(pdf).pages
    assert (round(float(page.mediabox.width), 3), round(float(page.mediabox.height), 3)) \
        == PAGE_PT
    said = [ln for ln in capsys.readouterr().err.splitlines() if "not found" in ln]
    assert len(said) == 1 and "Nimbus Sans or Arial not found, drawing in DejaVu Sans" in said[0]


def test_committed_each_mark_is_the_committed_array(d):
    """Per phase four curves against m, light (350 K) to dark (700 K), marker of the phase;
    the dashed line at m = 8; the shared y axis to 1.08 times the largest value; the
    package's limits, ticks and legends."""
    from matplotlib.colors import to_rgba
    ymax = 1.08 * max(d[f"S_loc_meV_per_K_{p}"].max() for p in PHASES)
    with ps.figure_style():
        fig = _load().figure()
        fig.canvas.draw()
        for p in PHASES:
            shades = []
            for j, t in enumerate(TEMPS):
                line = _by_gid(fig, f"S_loc_{p}_{t}K")
                np.testing.assert_array_equal(line.get_xdata(), M)
                np.testing.assert_array_equal(line.get_ydata(), d[f"S_loc_meV_per_K_{p}"][j])
                assert line.get_marker() == ls.MK[p] and line.get_color() == ls.grad(ls.COL[p], j, 4)
                shades.append(sum(to_rgba(line.get_color())[:3]))
            assert shades == sorted(shades, reverse=True), p          # light to dark
            v = _by_gid(fig, f"m_used_{p}")
            assert list(v.get_xdata()) == [8, 8] and v.get_linestyle() == "--"
            ax = _by_gid(fig, f"axes_{p}")
            assert ax.get_xlim() == (1, 25) and ax.get_ylim() == pytest.approx((0, ymax))
            assert [int(x) for x in ax.get_xticks()] == [2, 4, 6, 8, 12, 16, 24]
            assert ax.get_xlabel() == "Neighbors $m$"
            assert _by_gid(fig, f"title_{p}").get_text() == ls.GREEK[p]
            assert [t.get_text() for t in _by_gid(fig, f"legend_{p}").get_texts()] == \
                [f"{t} K" for t in TEMPS]
        assert _by_gid(fig, "axes_gamma").get_ylabel() == \
            r"$S_\mathrm{loc}^{(\mathrm{Li})}$ [meV/atom$_\mathrm{Li}$/K]"
        assert [round(v, 6) for v in fig.get_size_inches()] == [round(164 / 25.4, 6), 2.05]
    matplotlib.pyplot.close(fig)


def test_committed_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    """A figure drawn before and after the page renders to the same pixels, and the
    rcParams and mathtext constants are back."""
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                dict(matplotlib.rcParams))

    def render():
        with ps.figure_style():
            fig, ax = matplotlib.pyplot.subplots(figsize=(3, 2))
            ax.plot([2, 8, 24], [1, 0.5, 0.7])
            ax.set_xlabel(r"$S_\mathrm{loc}$ against $m$")
            fig.set_dpi(60)
            fig.canvas.draw()
            px = np.asarray(fig.canvas.buffer_rgba()).copy()
        matplotlib.pyplot.close(fig)
        return px

    before_px, before = render(), state()
    _load().draw(tmp_path)
    assert state() == before
    np.testing.assert_array_equal(render(), before_px)


# ------------------------------------------------------------------ arrays
#: sha256 of the committed arrays. A legitimate change of the arrays updates the pin.
ARRAYS_SHA256 = {
    "si_lps_mscan.npz": "0b14fc9728599093c7f8c9e47d201ee676228e5daaf5fc9ff9d9c7abcf726f1c",
}


def test_committed_arrays_are_the_pinned_ones():
    """The committed arrays, byte for byte, and nothing else in figdata/ but the note."""
    for name, sha in ARRAYS_SHA256.items():
        assert hashlib.sha256((FIGDATA / name).read_bytes()).hexdigest() == sha, name
    assert sorted(p.name for p in FIGDATA.iterdir()) == ["provenance.md", "si_lps_mscan.npz"]


def test_committed_no_array_carries_a_path_or_a_name(d):
    """Plain keys and numbers only."""
    for key, a in d.items():
        assert a.dtype.kind in "if", (key, a.dtype)
        assert "/" not in key and key.isascii()
