"""figures/si/lps_nstates and si/lps_lagscan_{gamma,beta,alpha}: the Li3PS4 K-selection SI figures, drawn from their committed arrays.

Bare clone only (``test_committed_*``): the K of every polymorph, element and
temperature is the one Table S5 (``tab:frames``) and the captions state; the lag-scan
pages draw that K and K + 1 at every temperature; every drawn mark is the committed array it claims to be; the pages are the
published size and draw without Arial; drawing leaves matplotlib as it found it; the
committed arrays are the pinned ones; no array carries a path.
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

PHASES = ("alpha", "beta", "gamma")
LAGSCAN = {p: f"si_lps_lagscan_{p}" for p in PHASES}
DIRS = ("si_lps_nstates",) + tuple(LAGSCAN.values())


def _dir(artifact):
    """The figure directory under figures/ of an artifact named as its npz is."""
    return "si/" + artifact.removeprefix("si_")


TEMPS = list(range(300, 801, 25))
#: the published files' MediaBox, pt (pdfinfo, manuscript a7aef92): 164 x 77 mm and
#: 164 x 170 mm
PAGE_PT = {"si_lps_nstates": (464.882, 218.268), **{d: (464.882, 481.89) for d in LAGSCAN.values()}}


def _ranges(spec):
    """{T: K} from [(K, T_from, T_to), ...]."""
    out = {}
    for k, a, b in spec:
        out.update({t: k for t in range(a, b + 1, 25)})
    assert sorted(out) == TEMPS
    return out


#: Table S5 (tab:frames) of the manuscript at a7aef92, Li3PS4 rows: K_Li, K_S
TABLE_S5_LI = {"alpha": _ranges([(4, 300, 800)]),
               "beta": _ranges([(2, 300, 350), (3, 375, 475), (4, 500, 800)]),
               "gamma": _ranges([(2, 300, 750), (4, 775, 800)])}
TABLE_S5_S = {"alpha": 2, "beta": 3, "gamma": 3}


def _npz(directory):
    with np.load(FIGURES / _dir(directory) / "figdata" / f"{directory}.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def ns():
    return _npz("si_lps_nstates")


@pytest.fixture(scope="module")
def ls():
    return {p: _npz(d) for p, d in LAGSCAN.items()}


# ------------------------------------------------------------------ the numbers
def test_committed_k_is_table_s5s(ns):
    """Every K of the summary page is Table S5's; S has one K per polymorph."""
    np.testing.assert_array_equal(ns["temperatures_K"], TEMPS)
    for p in PHASES:
        assert ns[f"K_Li_{p}"].tolist() == [TABLE_S5_LI[p][t] for t in TEMPS], p
        assert ns[f"K_S_{p}"].tolist() == [TABLE_S5_S[p]] * 21, p
    # the gamma caption: "At 775 K the models with three and four states pass the tests,
    # and K_Li = 4"
    assert ns["K_Li_gamma"][TEMPS.index(775)] == 4


def test_committed_each_lagscan_page_draws_k_and_k_plus_one(ns, ls):
    """At each of the 21 temperatures the page has the model with the summary's K and the
    one with K + 1: 32 lags from the training lag, 0.18 ps, to a quarter of the run
    (1.25 ns; 0.875 ns for alpha 300 K, whose model saw 1.5-5 ns only), the eigenvalues
    descending from lambda_1 = 1."""
    for p, d in ls.items():
        np.testing.assert_array_equal(d["temperatures_K"], TEMPS)
        np.testing.assert_array_equal(d["K"], ns[f"K_Li_{p}"])
        keys = {"temperatures_K", "K"}
        for t, k in zip(TEMPS, d["K"].tolist()):
            for kk in (k, k + 1):
                lags, eig = d[f"lags_ps_{t}K_K{kk}"], d[f"eig_{t}K_K{kk}"]
                keys |= {f"lags_ps_{t}K_K{kk}", f"eig_{t}K_K{kk}"}
                assert lags.shape == (32,) and eig.shape == (32, kk), (p, t, kk)
                assert lags[0] == 0.18 and (np.diff(lags) > 0).all()
                want_end = 874.998 if (p, t) == ("alpha", 300) else 1249.998
                assert lags[-1] == pytest.approx(want_end, abs=1e-9), (p, t, kk)
                assert abs(eig[0, 0] - 1.0) < 1e-9
                assert (np.diff(eig, axis=1) <= 1e-12).all(), (p, t, kk)
        assert set(d) == keys, p


# ------------------------------------------------------------------ the pages
def _load(directory):
    return paper.load(_dir(directory))


def test_committed_the_pages_are_the_published_size_and_draw_without_arial(tmp_path,
                                                                          monkeypatch):
    """Drawn in DejaVu Sans when Arial is not available, each page keeps the published
    MediaBox and its one REFERENCE file."""
    PdfReader = ps.figures_extra("pypdf", "this test").PdfReader
    monkeypatch.delenv(ps.FONT_DIR_VARIABLE, raising=False)
    monkeypatch.setattr(ps, "arial_available", lambda: False)
    for d in DIRS:
        mod = _load(d)
        (pdf,) = mod.draw(tmp_path / d)
        assert [pdf.name] == list(mod.REFERENCE)
        assert mod.REFERENCE[pdf.name] == f"SI/SI_LPS_{d.split('si_lps_')[1]}.pdf"
        (page,) = PdfReader(pdf).pages
        box = page.mediabox
        assert (round(float(box.width), 3), round(float(box.height), 3)) == PAGE_PT[d], d


def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, (gid, found)
    return found[0]


def test_committed_each_mark_is_the_committed_array(ns, ls):
    """Summary: per element and phase, the step line and the markers are the K at the 21
    temperatures. Lag scans: per temperature, the K model's eigenvalues solid in the
    colour of their index, the K + 1 model's first K solid and its last in ink, dashed;
    the 'K = ' label is the model's K."""
    from matplotlib.colors import to_rgba
    lam_col = {1: "#999999", 2: "#0072B2", 3: "#D55E00", 4: "#009E73", 5: "#E69F00"}
    with ps.figure_style():
        fig = _load("si_lps_nstates").figure()
        for el in ("Li", "S"):
            for p in PHASES:
                for gid in (f"step_{el}_{p}", f"K_{el}_{p}"):
                    line = _by_gid(fig, gid)
                    np.testing.assert_array_equal(line.get_xdata(), TEMPS)
                    np.testing.assert_array_equal(line.get_ydata(), ns[f"K_{el}_{p}"])
        assert [_by_gid(fig, f"letter_{el}_{p}").get_text()
                for el in ("Li", "S") for p in PHASES] == list("abcdef")
        matplotlib.pyplot.close(fig)
        for p, d in ls.items():
            fig = _load(LAGSCAN[p]).figure()
            for t, k in zip(TEMPS, d["K"].tolist()):
                assert _by_gid(fig, f"title_{t}K").get_text() == f"{t} K"
                for kk, extra in ((k, False), (k + 1, True)):
                    g = f"{t}K_K{kk}"
                    lags, eig = d[f"lags_ps_{g}"], d[f"eig_{g}"]
                    solid = kk - 1 if extra else kk
                    for i in range(1, solid + 1):
                        line = _by_gid(fig, f"{g}_lam{i}")
                        np.testing.assert_array_equal(line.get_xdata(), lags)
                        np.testing.assert_array_equal(line.get_ydata(), eig[:, i - 1])
                        assert to_rgba(line.get_color()) == to_rgba(lam_col[i])
                        assert line.get_linestyle() == "-"
                    if extra:
                        line = _by_gid(fig, f"{g}_lam{kk}_extra")
                        np.testing.assert_array_equal(line.get_ydata(), eig[:, -1])
                        assert to_rgba(line.get_color()) == to_rgba(ps.INK)
                        assert line.get_linestyle() == "--"
                    else:
                        assert not fig.findobj(lambda a, g=g, kk=kk:
                                               a.get_gid() == f"{g}_lam{kk}_extra")
                    assert _by_gid(fig, f"{g}_K").get_text() == rf"$K = \mathrm{{{kk}}}$"
                    ax = _by_gid(fig, f"axes_{g}")
                    assert ax.get_xlim() == (0.18, 1000.0) and ax.get_ylim() == (-0.85, 1.05)
            assert len([a for a in fig.axes if (a.get_gid() or "").startswith("axes_")]) == 42
            matplotlib.pyplot.close(fig)


def test_committed_the_lag_axes_carry_their_minor_ticks():
    """Every lag axis has the unlabelled minor ticks at 2-9 of each decade that the
    published pages show (matplotlib 3.10 drew them by default; 3.11's default locator
    draws none on these axes, so the page sets them)."""
    want = sorted(m * 10.0 ** e for e in (-1, 0, 1, 2) for m in range(2, 10))
    with ps.figure_style():
        fig = _load("si_lps_lagscan_beta").figure()
        fig.canvas.draw()
        axes = [a for a in fig.axes if (a.get_gid() or "").startswith("axes_")]
        assert len(axes) == 42
        for ax in axes:
            lo, hi = ax.get_xlim()
            locs = [x for x in ax.xaxis.get_minorticklocs() if lo <= x <= hi]
            np.testing.assert_allclose(sorted(locs), want, rtol=1e-12)
            ticks = ax.xaxis.get_minor_ticks()
            assert ticks and all(t.tick1line.get_visible() for t in ticks)
            assert all(t.label1.get_text() == "" for t in ticks)
    matplotlib.pyplot.close(fig)


def _render_rgba(draw):
    """The RGBA pixels of a figure built and rendered inside figure_style()."""
    with ps.figure_style():
        fig = draw()
        fig.set_dpi(60)
        fig.canvas.draw()
        px = np.asarray(fig.canvas.buffer_rgba()).copy()
    matplotlib.pyplot.close(fig)
    return px


def test_committed_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    """The package patched matplotlib's mathtext constants and left them patched. Here a
    figure drawn before and after the four pages renders to the same pixels, and the
    constants and rcParams are back."""
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                dict(matplotlib.rcParams))

    def other():
        fig, ax = matplotlib.pyplot.subplots(figsize=(3, 2))
        ax.plot([0.1, 1, 10], [1, 0.5, 0.2])
        ax.set_xlabel(r"$\lambda_k^{2}$ and $S_\mathrm{config}$")
        return fig

    before_px, before = _render_rgba(other), state()
    for d in DIRS:
        _load(d).draw(tmp_path / d)
        assert state() == before, d
    np.testing.assert_array_equal(_render_rgba(other), before_px)


# ------------------------------------------------------------------ arrays
#: sha256 of each committed array. A legitimate change of a file updates its pin.
ARRAYS_SHA256 = {
    "si/lps_nstates/si_lps_nstates.npz":
        "a375b65a00475d050f445084e5c6cd66a43aa922acbe32a536e8a983688476d9",
    "si/lps_lagscan_gamma/si_lps_lagscan_gamma.npz":
        "abfcee544680af68c8505847b06f5183ac8380ea4079ab4008be4d346145a828",
    "si/lps_lagscan_beta/si_lps_lagscan_beta.npz":
        "90f996377a81750e93bb1af5f22f0b5a507062b6eb228e928bd6ae07853a847b",
    "si/lps_lagscan_alpha/si_lps_lagscan_alpha.npz":
        "0a635a4ff26e70f16649616d807f645fa4dd90fdbbc84f2e7d3034df62d1377e",
}


def test_committed_arrays_are_the_pinned_ones():
    """Each committed npz, byte for byte."""
    for rel, sha in ARRAYS_SHA256.items():
        folder, name = rel.rsplit("/", 1)
        got = hashlib.sha256((FIGURES / folder / "figdata" / name).read_bytes()).hexdigest()
        assert got == sha, rel
    assert len(ARRAYS_SHA256) == 4


def test_committed_no_array_carries_a_path_or_a_name():
    """Plain keys and numbers: no string or object array that could carry the JSONs'
    `source` paths."""
    for d in DIRS:
        z = _npz(d)
        for key, a in z.items():
            assert a.dtype.kind in "if", (d, key, a.dtype)
            assert "/" not in key and key.isascii()
