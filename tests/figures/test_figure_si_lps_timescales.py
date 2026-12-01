"""figures/si/lps_timescales: the Li3PS4 SI figure on Li timescales, drawn from its committed arrays.

Bare clone only (``test_committed_*``): the arrays are the 3 x 21 shares and the
18 spectra on one grid, each spectrum with area 3 per Li; the numbers the SI text states
about this figure (the short-visit shares of beta at 425-525 K and of alpha at 375 K,
and the Li spectral weight below h / 1 ps at 300 and 800 K) are those of the arrays at
the text's precision; every drawn mark is the committed array it claims to be; the page
is the published size and draws without Nimbus Sans or Arial, saying so once; drawing
leaves matplotlib as it found it; the committed arrays are the pinned ones; no array
carries a path.
"""
import hashlib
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
import lps_timescales_potential as lt  # noqa: E402

DIR = "si/lps_timescales"
FIGDATA = FIGURES / DIR / "figdata"
PHASES = ("gamma", "beta", "alpha")
SHARE_T = [float(t) for t in range(300, 801, 25)]
VDOS_T = [300, 400, 500, 600, 700, 800]
#: the published file's MediaBox, pt (pdfinfo): 164 mm x 1.95 in
PAGE_PT = (464.882, 140.4)
#: h / (1 ps) in meV: the energy of a vibrational period of 1 ps
H_MEV_PS = 4.135667696


@pytest.fixture(scope="module")
def d():
    with np.load(FIGDATA / "si_lps_timescales.npz") as z:
        return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ the numbers
def test_committed_the_arrays_are_the_shares_and_the_eighteen_spectra(d):
    want = {"E_meV", "vdos_T_K"}
    want |= {f"share_T_K_{p}" for p in PHASES} | {f"share_lt_1ps_percent_{p}" for p in PHASES}
    want |= {f"g_Li_per_meV_{p}_{t}K" for p in PHASES for t in VDOS_T}
    assert set(d) == want and len(d) == 26
    np.testing.assert_array_equal(d["vdos_T_K"], VDOS_T)
    e = d["E_meV"]
    assert e.shape == (1025,) and e[0] == 0 and e[-1] == pytest.approx(344.639, abs=1e-3)
    np.testing.assert_allclose(np.diff(e), e[1], rtol=1e-9)
    for p in PHASES:
        np.testing.assert_array_equal(d[f"share_T_K_{p}"], SHARE_T)
        s = d[f"share_lt_1ps_percent_{p}"]
        assert s.dtype == np.float64 and s.shape == (21,) and (s >= 0).all() and (s <= 100).all()
        for t in VDOS_T:
            g = d[f"g_Li_per_meV_{p}_{t}K"]
            assert g.dtype == np.float32 and g.shape == (1025,) and (g >= 0).all()
            # area 3 per Li; the doubled first bin adds g(0) dE / 2, at most 0.001 here
            area = np.trapezoid(g.astype(np.float64), e)
            assert 3.0 - 1e-6 < area < 3.001, (p, t, area)
            assert area - 3.0 == pytest.approx(g[0] / 2 * e[1] / 2, abs=1e-6), (p, t)


def test_committed_the_si_text_states_these_shares(d):
    """Supplemental_Material.tex (the direct-sum paragraph): between 425 and 475 K the Li
    atoms of beta "spend less than 1% of the time in visits shorter than 1 ps"; "This
    share reaches 3% at 525 K in beta and 11% at 375 K in alpha"."""
    beta = dict(zip(SHARE_T, d["share_lt_1ps_percent_beta"]))
    alpha = dict(zip(SHARE_T, d["share_lt_1ps_percent_alpha"]))
    assert all(beta[t] < 1.0 for t in (425.0, 450.0, 475.0))
    assert f"{beta[525.0]:.0f}" == "3" and f"{alpha[375.0]:.0f}" == "11"
    # measured: 2.906 % and 11.332 %
    assert beta[525.0] == pytest.approx(2.9064, abs=1e-4)
    assert alpha[375.0] == pytest.approx(11.332, abs=1e-3)


def test_committed_less_than_three_percent_of_the_li_weight_is_slower_than_1_ps(d):
    """Supplemental_Material.tex: "Less than 3% of the Li spectral weight has a period
    longer than 1 ps, at 300 and at 800 K alike": the drawn spectrum's area below
    h / (1 ps) = 4.136 meV over its whole area (measured at most 2.26 %, alpha at 800 K;
    beta 2.24 %)."""
    e = d["E_meV"]
    worst = 0.0
    for p in PHASES:
        for t in (300, 800):
            g = d[f"g_Li_per_meV_{p}_{t}K"].astype(np.float64)
            m = e <= H_MEV_PS
            below = np.trapezoid(np.append(g[m], np.interp(H_MEV_PS, e, g)),
                                 np.append(e[m], H_MEV_PS))
            share = below / np.trapezoid(g, e)
            assert share < 0.03, (p, t, share)
            worst = max(worst, share)
    assert worst == pytest.approx(0.02261, abs=1e-5)


# ------------------------------------------------------------------ the page
def _load():
    return paper.load(DIR)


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
    assert [pdf.name] == list(mod.REFERENCE) == ["si_lps_timescales.pdf"]
    assert mod.REFERENCE[pdf.name] == "SI/SI_LPS_timescales.pdf"
    (page,) = PdfReader(pdf).pages
    assert (round(float(page.mediabox.width), 3), round(float(page.mediabox.height), 3)) \
        == PAGE_PT
    said = [ln for ln in capsys.readouterr().err.splitlines() if "not found" in ln]
    assert len(said) == 1 and "Nimbus Sans or Arial not found, drawing in DejaVu Sans" in said[0]


def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, (gid, found)
    return found[0]


def test_committed_each_mark_is_the_committed_array(d):
    """a: per phase the shares against temperature, marker and colour of the phase;
    b: per phase six spectra, light (300 K) to dark (800 K), with a six-step key; the
    panel letters a and b; the limits and ticks of the package."""
    from matplotlib.colors import to_rgba
    with ps.figure_style():
        fig = _load().figure()
        fig.canvas.draw()
        for p in PHASES:
            line = _by_gid(fig, f"share_{p}")
            np.testing.assert_array_equal(line.get_xdata(), d[f"share_T_K_{p}"])
            np.testing.assert_array_equal(line.get_ydata(), d[f"share_lt_1ps_percent_{p}"])
            assert line.get_marker() == lt.MK[p] and to_rgba(line.get_color()) == to_rgba(lt.COL[p])
            shades = []
            for k, t in enumerate(VDOS_T):
                line = _by_gid(fig, f"g_Li_{p}_{t}K")
                np.testing.assert_array_equal(line.get_xdata(), d["E_meV"])
                np.testing.assert_array_equal(line.get_ydata(), d[f"g_Li_per_meV_{p}_{t}K"])
                assert line.get_color() == lt.grad(lt.COL[p], k, 6)
                assert _by_gid(fig, f"key_{p}_{k}").get_color() == line.get_color()
                shades.append(sum(to_rgba(line.get_color())[:3]))
            assert shades == sorted(shades, reverse=True), p          # light to dark
            ax = _by_gid(fig, f"axes_vdos_{p}")
            assert ax.get_xlim() == (0, 90) and ax.get_ylim() == (0, 0.2)
            assert _by_gid(fig, f"title_{p}").get_text() == lt.GREEK[p]
        a = _by_gid(fig, "axes_share")
        assert a.get_xlim() == (285, 815) and a.get_ylim() == (0, 85)
        assert a.get_ylabel() == "Time in visits < 1 ps [%]"
        assert [t.get_text() for t in _by_gid(fig, "legend").get_texts()] == \
            [lt.GREEK[p] for p in PHASES]
        assert [_by_gid(fig, f"letter_{x}").get_text() for x in "ab"] == ["a", "b"]
        assert [round(v, 6) for v in fig.get_size_inches()] == [round(164 / 25.4, 6), 1.95]
    matplotlib.pyplot.close(fig)


def test_committed_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    """The package set its rcParams at import and left them; here a figure drawn before
    and after the page renders to the same pixels, and the rcParams and mathtext
    constants are back."""
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                dict(matplotlib.rcParams))

    def render():
        with ps.figure_style():
            fig, ax = matplotlib.pyplot.subplots(figsize=(3, 2))
            ax.plot([0.1, 1, 10], [1, 0.5, 0.2])
            ax.set_xlabel(r"$g_\mathrm{Li}(E)$ and $S_\mathrm{config}$")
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
    "si_lps_timescales.npz": "1c161a9b953c39c598467ee54d88eb26a73151a540d13b5b23c453297560ac0b",
}


def test_committed_arrays_are_the_pinned_ones():
    """The committed arrays, byte for byte, and nothing else in figdata/ but the note."""
    for name, sha in ARRAYS_SHA256.items():
        assert hashlib.sha256((FIGDATA / name).read_bytes()).hexdigest() == sha, name
    assert sorted(p.name for p in FIGDATA.iterdir()) == ["provenance.md", "si_lps_timescales.npz"]


def test_committed_no_array_carries_a_path_or_a_name(d):
    """Plain keys and numbers only."""
    for key, a in d.items():
        assert a.dtype.kind in "if", (key, a.dtype)
        assert "/" not in key and key.isascii()
