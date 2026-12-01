"""figures/si/lps_t0scan: free energies for different reference temperatures, drawn from its committed arrays.

Bare clone (``test_committed_*``): the numbers the SI prints for this figure and the page
prints are the recorded ones (manuscript ``2233421``: the $\\gamma\\rightarrow\\beta$ crossings
589, 600, 597, 595 K with their $2\\sigma$, "589--600 K", $F_\\alpha-F_\\beta$ at 800 K for each
$T_0$, and a zero below 1000 K only for $T_0 = 350$ K); every drawn mark is the committed array it
claims to be; the page is the published size and draws without Nimbus Sans or Arial.
"""
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
sys.path.insert(0, str(FIGURES / "common"))
import paper  # noqa: E402
import paperstyle as ps  # noqa: E402

DIRECTORY = "si/lps_t0scan"
#: the published file's MediaBox, pt: 164 mm x 3.45 in
PAGE_PT = ("464.8818897638", "248.4")
KEYS = ("300", "325", "337p5", "350")
#: Supplemental_Material.tex at 2233421: the caption of fig:si_lps_t0scan and the sentence before
#: it; the crossings as the page prints them (SI_LPS_t0scan.pdf)
CROSSINGS = {"300": "589 $\\pm$ 15 K", "325": "600 $\\pm$ 16 K", "337p5": "597 $\\pm$ 15 K",
             "350": "595 $\\pm$ 13 K"}
DF_800K = {"300": ("0.69", "0.34"), "325": ("0.69", "0.32"), "337p5": ("0.62", "0.61"),
           "350": ("0.18", "0.65")}
#: the page's labels of panel b
LABELS_B = {"300": "zero: none\nlower end: 967 K", "325": "zero: none\nlower end: 976 K",
            "337p5": "zero: none\nlower end: 804 K", "350": "zero: 875 K\nlower end: 680 K"}


@pytest.fixture(scope="module")
def t0():
    with np.load(FIGURES / DIRECTORY / "figdata" / "si_lps_t0scan.npz") as z:
        return {k: z[k] for k in z.files}


def test_committed_the_si_prints_these_numbers(t0):
    """SI: "For T0 from 300 to 350 K, the gamma -> beta transition lies at 589--600 K, whereas
    F_alpha - F_beta at 800 K is 0.69+-0.34, 0.69+-0.32, 0.62+-0.61 and 0.18+-0.65 meV/atom for
    T0 = 300, 325, 337.5 and 350 K, and crosses zero below 1000 K only for T0 = 350 K"."""
    np.testing.assert_array_equal(t0["T0_K"], [300.0, 325.0, 337.5, 350.0])
    cross = {k: (float(t0[f"cross_K_{k}"]), float(t0[f"cross_2sigma_K_{k}"])) for k in KEYS}
    assert {k: f"{x:.0f} $\\pm$ {e:.0f} K" for k, (x, e) in cross.items()} == CROSSINGS
    xs = [x for x, _ in cross.values()]
    assert (f"{min(xs):.0f}", f"{max(xs):.0f}") == ("589", "600")
    for k, want in DF_800K.items():
        got = (f"{float(t0[f'dF_800K_{k}']):.2f}", f"{float(t0[f'dF_800K_2sigma_{k}']):.2f}")
        assert got == want, k
        i = int(np.flatnonzero(t0[f"b_T_{k}"] == 800)[0])
        assert t0[f"b_dF_{k}"][i] == t0[f"dF_800K_{k}"] and t0[f"b_2s_{k}"][i] == t0[f"dF_800K_2sigma_{k}"]
    zero = {k: float(t0[f"zero_K_{k}"]) for k in KEYS}
    assert [k for k, v in zero.items() if np.isfinite(v)] == ["350"] and f"{zero['350']:.0f}" == "875"
    # alpha at every T0 is the mean of five runs (caption)
    assert all(int(t0[f"alpha_runs_{k}"]) == 5 for k in KEYS)


def test_committed_the_marks_are_where_the_numbers_say(t0):
    """Each crossing is where the drawn F_beta - F_gamma changes sign; each lower end where the
    drawn band's lower edge reaches zero (searched from 400 K, inside the drawn 600-1000 K)."""
    for k in KEYS:
        T, d = t0[f"a_T_beta_{k}"], t0[f"a_dF_beta_{k}"]
        i = int(np.flatnonzero(d[:-1] * d[1:] < 0)[0])
        assert T[i] < float(t0[f"cross_K_{k}"]) < T[i + 1], k
        T, lo = t0[f"b_T_{k}"], t0[f"b_dF_{k}"] - t0[f"b_2s_{k}"]
        i = int(np.flatnonzero(lo[:-1] * lo[1:] < 0)[0])
        assert T[i] < float(t0[f"lower_K_{k}"]) < T[i + 1], k
        assert T[0] == 600 and T[-1] == 1000


def _by_gid(fig, gid):
    found = fig.findobj(lambda a: a.get_gid() == gid)
    assert len(found) == 1, (gid, found)
    return found[0]


def test_committed_each_mark_is_the_committed_array(t0):
    with ps.figure_style():
        fig = paper.load(DIRECTORY).figure()
        for k in KEYS:
            for p in ("beta", "alpha"):
                ln = _by_gid(fig, f"a_{p}_{k}")
                np.testing.assert_array_equal(ln.get_xdata(), t0[f"a_T_{p}_{k}"])
                np.testing.assert_array_equal(ln.get_ydata(), t0[f"a_dF_{p}_{k}"])
                v = _by_gid(fig, f"a_band_{p}_{k}").get_paths()[0].vertices
                n = len(t0[f"a_T_{p}_{k}"])
                np.testing.assert_array_equal(v[1:n + 1, 1], t0[f"a_dF_{p}_{k}"] - t0[f"a_2s_{p}_{k}"])
            ln = _by_gid(fig, f"b_alpha_{k}")
            np.testing.assert_array_equal(ln.get_xdata(), t0[f"b_T_{k}"])
            np.testing.assert_array_equal(ln.get_ydata(), t0[f"b_dF_{k}"])
            assert list(_by_gid(fig, f"a_cross_{k}").get_xdata()) == [float(t0[f"cross_K_{k}"])] * 2
            assert _by_gid(fig, f"a_cross_label_{k}").get_text() == CROSSINGS[k]
            assert _by_gid(fig, f"b_label_{k}").get_text() == LABELS_B[k]
            t = float(t0["T0_K"][KEYS.index(k)])
            assert list(_by_gid(fig, f"a_T0_{k}").get_xdata()) == [t]
            assert _by_gid(fig, f"a_{k}").get_title() == rf"$T_\mathrm{{0}}$ = {t:g} K"
        # the dashed zero only at 350 K; the dotted lower end in every column
        assert len(fig.findobj(lambda a: str(a.get_gid()).startswith("b_zero_"))) == 1
        assert len(fig.findobj(lambda a: str(a.get_gid()).startswith("b_lower_"))) == 4
        assert [_by_gid(fig, f"letter_{c}").get_text() for c in "ab"] == ["a", "b"]
        matplotlib.pyplot.close(fig)


def test_committed_the_page_is_its_size_and_draws_without_its_fonts(tmp_path, monkeypatch):
    import lps_fig3 as lf
    from matplotlib import font_manager

    def no_font(name, fallback_to_default=True, **kw):
        raise ValueError(name)

    monkeypatch.setattr(font_manager, "findfont", no_font)
    monkeypatch.setattr(ps, "arial_available", lambda: False)
    assert lf.face() == "DejaVu Sans"
    (pdf,) = paper.load(DIRECTORY).draw(tmp_path / "dejavu")
    monkeypatch.undo()
    w, h = PAGE_PT
    assert f"/MediaBox [ 0 0 {w} {h} ]".encode() in pdf.read_bytes()
    (pdf,) = paper.load(DIRECTORY).draw(tmp_path)
    assert f"/MediaBox [ 0 0 {w} {h} ]".encode() in pdf.read_bytes()


def _words(pdf: Path) -> Counter:
    exe = shutil.which("pdftotext")
    if exe is None:
        pytest.skip("pdftotext (poppler) is not installed")
    out = subprocess.run([exe, "-raw", str(pdf), "-"], check=True, capture_output=True, text=True).stdout
    return Counter(out.split())
