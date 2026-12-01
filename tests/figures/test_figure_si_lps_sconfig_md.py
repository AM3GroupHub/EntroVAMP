"""figures/si/lps_sconfig and si/lps_md: two Li3PS4 SI figures, drawn from their committed arrays.

Bare clone only (``test_committed_*``): the S_config arrays are at the paper's 25 temperatures
up to 800 K (300-400 K every 12.5 K); at the 115 points drawn from the main grid's run (seed
42) they are the reference values (the smallest K that passed the usability check, as in the
paper) and agree with this
repository's own recomputation (``experiments/entropy_lps/expected/lps_sconfig.json``) at the
precision that table prints; Li of alpha at 300-400 K is the mean over its runs; the cell at
350 K is the reference-entropy table's S_config (``tab:si_lps_ref``); the S_vib drawn equals
the repository's record (``lps_svib.json``) at the eight of its nine chains the page draws;
what the SI text and caption say of the MD figure (gamma to 800 K, D_Li below 1e-8 cm^2/s not
drawn, D_Li above 1e-7 cm^2/s from 375, 425 and 675 K, the 2 sigma errors of U and V smaller
than the symbols) holds on the committed arrays; panel f counts reoriented PS4 of 64; every
drawn mark is the committed array it claims to be, and the invisible P
mean-squared-displacement axes is not drawn; the pages are the published size and draw
without Nimbus Sans or Arial; drawing leaves matplotlib as it found it; the committed arrays
are the pinned ones; no array carries a path.
"""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
EXP = REPO / "experiments" / "entropy_lps" / "expected"
sys.path.insert(0, str(FIGURES / "common"))
import paper  # noqa: E402
import paperstyle as ps  # noqa: E402
import lps_sconfig_md as lsm  # noqa: E402

PHASES = ("gamma", "beta", "alpha")
DIRS = ("si_lps_sconfig", "si_lps_md")
#: style.J_PER_MEV of the package: J/mol per meV per particle
J_PER_MEV = 96.48533212
#: the main grid of the MD (300-800 K every 25 K) and the S_config page's temperatures: the
#: paper's grid up to 800 K (Supplemental_Material.tex at 2233421: "300-400 K in steps of
#: 12.5 K, 425-800 K in steps of 25 K")
TEMPS = list(range(300, 801, 25))
SC_TEMPS = [300 + 12.5 * k for k in range(9)] + list(range(425, 801, 25))
#: the published files' MediaBox, pt (pdfinfo, manuscript 2233421): 164 mm x 2.05 in and
#: 164 mm x 3.45 in
PAGE_PT = {"si_lps_sconfig": (464.882, 147.6), "si_lps_md": (464.882, 248.4)}
#: the points of the S_config page NOT drawn from the main grid's run (seed 42): Li of alpha
#: at 300-400 K (the mean over its runs), S of alpha at 325-400 K (the mean over its runs),
#: S of gamma and alpha at 300 K (the models warm-started at 300 K)
NOT_MAIN_GRID = ({("alpha", "Li", t) for t in (300, 325, 350, 375, 400)}
                 | {("alpha", "S", t) for t in (300, 325, 350, 375, 400)}
                 | {("gamma", "S", 300)})
#: Li of alpha at 300-400 K, mean over its runs (five; four at 400 K), J/(K mol) per Li: the
#: package's `figures/data/sconfig/alpha_Li_sconfig_300_400K.csv`, column `mean` (4 decimals)
ALPHA_LI_MEAN = {300: 0.0381, 312.5: 0.0687, 325: 0.2491, 337.5: 0.3864, 350: 0.607,
                 362.5: 1.3049, 375: 2.3584, 387.5: 3.2913, 400: 4.1234}
#: tab:si_lps_ref (Supplemental_Material.tex at 2233421): S_config at T0 = 350 K, J/(K mol)
TAB_SI_LPS_REF_SCONFIG = {"gamma": "0.008", "beta": "0.010", "alpha": "0.228"}
#: alpha's S_config at 350 K in the package's `tables/free_energy/reference_entropies_350K.csv`
#: (column `Sconfig_J_Kmol_atom`, 4 decimals): the mean of the five runs' cells, which the page
#: does not draw; the page's cell is 3/8 x the mean Li of five runs + 4/8 x the mean S of four
#: runs, 0.2285 exactly, a tie at the third decimal
ALPHA_SCONFIG_350_REFERENCE = 0.2284


def _dir(artifact):
    return "si/" + artifact.removeprefix("si_")


def _npz(directory):
    with np.load(FIGURES / _dir(directory) / "figdata" / f"{directory}.npz") as z:
        return {k: z[k] for k in z.files}


@pytest.fixture(scope="module")
def sc():
    return _npz("si_lps_sconfig")


@pytest.fixture(scope="module")
def md():
    return _npz("si_lps_md")


# ------------------------------------------------------------------ S_config
def test_committed_sconfig_arrays_are_the_three_curves_of_each_polymorph(sc):
    """25 temperatures; the Li part everywhere; the cell and the S part NaN only where the S
    value does not exist (gamma and alpha at 312.5 K), which the page skips."""
    np.testing.assert_array_equal(sc["temperatures_K"], SC_TEMPS)
    assert set(sc) == {"temperatures_K"} | {f"{k}_{p}" for k in ("cell", "li_part", "s_part")
                                            for p in PHASES}
    for p in PHASES:
        for k in ("cell", "li_part", "s_part"):
            a = sc[f"{k}_{p}"]
            assert a.shape == (25,) and (a[np.isfinite(a)] >= 0).all(), (p, k)
        assert np.isfinite(sc[f"li_part_{p}"]).all()
        nan = sorted(np.array(SC_TEMPS)[~np.isfinite(sc[f"cell_{p}"])].tolist())
        assert nan == ([] if p == "beta" else [312.5]), p
        np.testing.assert_array_equal(np.isfinite(sc[f"cell_{p}"]), np.isfinite(sc[f"s_part_{p}"]))


def test_committed_sconfig_is_the_reference_table_and_agrees_with_this_repositorys(sc):
    """At the 115 of the record's 126 points (21 temperatures x 3 polymorphs x Li, S) that the
    page draws from the main grid's run, back in J/(K mol) per atom of the element, its
    S_loc are the reference table's printed values (3 decimals), which lps_sconfig.json's
    `reference` holds; this repository's recomputation (`ours`, full precision) agrees
    within half a unit of that third decimal, 5e-4 (measured 4.996e-4). Where both parts
    are the main grid's, the cell is the table's 4-decimal S_config within its rounding
    (5e-5) and `ours` within 0.375 x 5e-4 + 0.5 x 5e-4 = 4.375e-4. The other 11 points
    are NOT_MAIN_GRID."""
    rec = json.loads((EXP / "lps_sconfig.json").read_text())
    assert rec["weights"] == {"Li": 0.375, "P": 0.125, "S": 0.5}
    reference, ours = rec["reference"]["points"], rec["ours"]["points"]
    ours_cell, reference_cell = (rec["ours"]["S_config_per_atom"],
                                 rec["reference"]["S_config_per_atom"])
    n, cells = 0, 0
    for p in PHASES:
        for t in TEMPS:
            i = SC_TEMPS.index(t)
            main = True
            for el, key, w in (("Li", "li_part", 3 / 8), ("S", "s_part", 4 / 8)):
                if (p, el, t) in NOT_MAIN_GRID:
                    main = False
                    continue
                s_loc = sc[f"{key}_{p}"][i] * J_PER_MEV / w
                assert round(s_loc, 3) == reference[f"{p}/{el}/{t}"]["S_loc_m8"], (p, el, t)
                assert abs(s_loc - round(s_loc, 3)) < 1e-12, (p, el, t)
                assert abs(s_loc - ours[f"{p}/{el}/{t}"]["S_loc"]) <= 5e-4, (p, el, t)
                n += 1
            if main:
                cell = sc[f"cell_{p}"][i] * J_PER_MEV
                assert abs(cell - reference_cell[f"{p}/{t}"]) <= 5e-5 + 1e-12, (p, t)
                assert abs(cell - ours_cell[f"{p}/{t}"]) <= 4.375e-4, (p, t)
                cells += 1
    assert n == 126 - len(NOT_MAIN_GRID) == 115 and cells == 63 - 6


def test_committed_li_of_alpha_at_300_400k_is_the_mean_over_its_runs(sc):
    """The caption says "Each value comes from one trajectory"; at 300-400 K the alpha Li part
    is the mean over its MD runs (five; four at 400 K), as the package's script draws it
    ("alpha at 300-400 K: mean over its five MD runs")."""
    for t, mean in ALPHA_LI_MEAN.items():
        s_loc = sc["li_part_alpha"][SC_TEMPS.index(t)] * J_PER_MEV / (3 / 8)
        assert round(s_loc, 4) == mean, t


def test_committed_the_cell_at_350k_is_tab_si_lps_ref(sc):
    """tab:si_lps_ref prints S_config at T0 = 350 K as 0.008, 0.010 and 0.228 J/(K mol): for
    gamma and beta the page's cell at 350 K, to the printed precision. For alpha the page's
    cell (0.2285, from the mean Li and the mean S over the runs) is a different estimator from
    the table's (0.2284, the mean of the per-run cells) and lies on a rounding tie, so it is
    held to the table's 4-decimal value within 1.5e-4 instead."""
    i = SC_TEMPS.index(350)
    for p in ("gamma", "beta"):
        assert f"{sc[f'cell_{p}'][i] * J_PER_MEV:.3f}" == TAB_SI_LPS_REF_SCONFIG[p], p
    alpha = sc["cell_alpha"][i] * J_PER_MEV
    assert alpha == pytest.approx(3 / 8 * 0.607 + 4 / 8 * 0.00175, abs=1e-12)
    assert abs(alpha - ALPHA_SCONFIG_350_REFERENCE) <= 1.5e-4
    assert f"{ALPHA_SCONFIG_350_REFERENCE:.3f}" == TAB_SI_LPS_REF_SCONFIG["alpha"]


def test_committed_the_two_parts_add_up_to_the_cell(sc):
    """S_config = (3 S_Li + 4 S_S) / 8 per atom of the cell (P has a single state)."""
    for p in PHASES:
        ok = np.isfinite(sc[f"cell_{p}"])
        np.testing.assert_allclose(sc[f"cell_{p}"][ok],
                                   (sc[f"li_part_{p}"] + sc[f"s_part_{p}"])[ok], rtol=1e-12)


# ------------------------------------------------------------------ MD
def test_committed_md_arrays_and_what_the_caption_says(md):
    """gamma up to 800 K, alpha and beta to 1000 K, the main grid only; D_Li below 1e-8
    cm^2/s not drawn (each drawn D is at least that, and every temperature not drawn is
    below it); e at 775, 800, 850, 900, 950 and 1000 K; f at every temperature of a-d."""
    full = TEMPS + [850, 900, 950, 1000]
    want = {"gamma": TEMPS, "beta": full, "alpha": full}
    keys = {"gr_T_K", "r_A", "g_PP"}
    for p in PHASES:
        T = md[f"T_K_{p}"]
        assert T.tolist() == want[p], p
        for q in ("U", "U_err", "V", "V_err", "Svib"):
            assert md[f"{q}_{p}"].shape == T.shape, (p, q)
            keys.add(f"{q}_{p}")
        assert (md[f"D_Li_{p}"] >= 1e-8).all()
        assert set(md[f"T_K_D_{p}"].tolist()) <= set(T.tolist())
        assert md[f"T_K_reoriented_{p}"].tolist() == want[p], p
        keys |= {f"T_K_{p}", f"T_K_D_{p}", f"D_Li_{p}", f"T_K_reoriented_{p}",
                 f"reoriented_{p}"}
    assert set(md) == keys
    # the temperatures dropped from panel d
    dropped = {p: sorted(set(md[f"T_K_{p}"].tolist()) - set(md[f"T_K_D_{p}"].tolist()))
               for p in PHASES}
    assert dropped == {"gamma": list(range(300, 551, 25)), "beta": [300, 325, 350],
                       "alpha": [300]}
    assert md["gr_T_K"].tolist() == [775, 800, 850, 900, 950, 1000]
    assert md["g_PP"].shape == (6, md["r_A"].size) == (6, 160)
    assert md["r_A"][0] < 4 and md["r_A"][-1] < 8          # the page's 4-8 A is covered


def test_committed_panel_f_counts_reoriented_ps4_of_64(md):
    """Whole numbers of the 64 PS4 tetrahedra of the cell; none reoriented below 600 K; all
    64 in alpha from 900 K and in beta at 1000 K (the package's script prints these counts
    from 700 K)."""
    for p in PHASES:
        n, T = md[f"reoriented_{p}"], md[f"T_K_reoriented_{p}"]
        assert ((n >= 0) & (n <= 64) & (n == np.round(n))).all(), p
        assert (n[T < 600] == 0).all(), p
    printed = {"gamma": {700: 0, 725: 0, 750: 1, 775: 4, 800: 12},
               "beta": {700: 1, 725: 0, 750: 3, 775: 10, 800: 15, 850: 28, 900: 48, 950: 63,
                        1000: 64},
               "alpha": {700: 4, 725: 9, 750: 22, 775: 37, 800: 40, 850: 59, 900: 64, 950: 64,
                         1000: 64}}
    for p, want in printed.items():
        T = md[f"T_K_reoriented_{p}"].tolist()
        assert {t: int(md[f"reoriented_{p}"][T.index(t)]) for t in want} == want, p


def test_committed_d_li_exceeds_1e7_from_the_temperatures_the_si_text_names(md):
    """Supplemental_Material.tex (at 2233421, as before): "The Li diffusion coefficient ...
    exceeds 10^-7 cm^2/s from 375 K in alpha, 425 K in beta and 675 K in gamma": the first
    drawn temperature from which it stays above."""
    for p, t0 in (("alpha", 375), ("beta", 425), ("gamma", 675)):
        T, D = md[f"T_K_D_{p}"], md[f"D_Li_{p}"]
        above = D > 1e-7
        assert above[T >= t0].all() and not above[T == T[T < t0].max()].any(), p


def test_committed_the_2sigma_errors_of_u_and_v_are_smaller_than_the_symbols(md):
    """The caption: "The 2 sigma errors of U and V are smaller than the symbols." Each
    error bar's half-length is below the radius of its 2.2 pt symbol in data units on
    the page (panel height 1.08 in = 77.76 pt; U over 280 meV, V over 1.8 A^3)."""
    pt_per_unit = {"U": MD_AH_PT / (-6660 - -6940), "V": MD_AH_PT / (21.2 - 19.4)}
    for p in PHASES:
        for q in ("U", "V"):
            assert (md[f"{q}_err_{p}"] * pt_per_unit[q] < 2.2 / 2).all(), (p, q)
            assert (md[f"{q}_err_{p}"] > 0).all()


MD_AH_PT = lsm.MD_AH * 72


def test_committed_svib_is_this_repositorys_record_at_its_nine_chains(md):
    """experiments/entropy_lps/expected/lps_svib.json pins nine chains (300, 600, 1000 K
    of each polymorph): its `S_vib_quantum_reference` is the column the page draws, and this
    repository's quantum S_vib reproduces it within the record's tolerance (1e-6
    J/(K mol)). Eight are drawn, equal to it to rounding of the unit conversion; gamma
    1000 K is not, the page drawing gamma to 800 K."""
    rec = json.loads((EXP / "lps_svib.json").read_text())
    assert len(rec["runs"]) == 9
    drawn = 0
    for run in rec["runs"].values():
        p, t = run["phase"], run["T_K"]
        T = md[f"T_K_{p}"].tolist()
        if (p, t) == ("gamma", 1000):
            assert t not in T
            continue
        s = md[f"Svib_{p}"][T.index(t)] * J_PER_MEV
        assert s == pytest.approx(run["S_vib_quantum_reference"], rel=0, abs=1e-12), (p, t)
        drawn += 1
    assert drawn == 8


# ------------------------------------------------------------------ the pages
def _load(directory):
    return paper.load(_dir(directory))


def _no_face(monkeypatch):
    """Neither Nimbus Sans nor Arial: the pages fall back to DejaVu Sans."""
    def findfont(*a, **k):
        raise ValueError("not here")
    monkeypatch.setattr(lsm, "font_manager", SimpleNamespace(findfont=findfont))
    monkeypatch.delenv(ps.FONT_DIR_VARIABLE, raising=False)
    monkeypatch.setattr(ps, "arial_available", lambda: False)


def test_committed_the_pages_are_the_published_size_and_draw_without_the_fonts(
        tmp_path, monkeypatch):
    PdfReader = ps.figures_extra("pypdf", "this test").PdfReader
    _no_face(monkeypatch)
    assert lsm.face() == "DejaVu Sans"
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


def test_committed_each_mark_is_the_committed_array(sc, md):
    """S_config: per polymorph the cell (solid, symbols) and the S part (dotted) where the S
    value exists, and the Li part (dashed) at every temperature, in its colour. MD: U and V
    with their error bars, S_vib, D_Li on a log axis, the six g_PP curves with their
    three-column legend, and the reoriented PS4; panels a-f, and no other axes (the
    package's invisible P mean-squared-displacement axes is not made)."""
    from matplotlib.colors import to_rgba
    with ps.figure_style():
        fig = _load("si_lps_sconfig").figure()
        T = sc["temperatures_K"]
        for p in PHASES:
            ok = np.isfinite(sc[f"cell_{p}"])
            for key, ls, mask in (("cell", "-", ok), ("li_part", "--", np.ones_like(ok)),
                                  ("s_part", ":", ok)):
                line = _by_gid(fig, f"{key}_{p}")
                np.testing.assert_array_equal(line.get_xdata(), T[mask])
                np.testing.assert_array_equal(line.get_ydata(), sc[f"{key}_{p}"][mask])
                assert line.get_linestyle() == ls and to_rgba(line.get_color()) == to_rgba(lsm.COL[p])
            assert _by_gid(fig, f"axes_{p}").get_ylim() == (0, 0.038)
        assert len(fig.axes) == 3
        matplotlib.pyplot.close(fig)

        fig = _load("si_lps_md").figure()
        for p in PHASES:
            for q in ("U", "V"):
                line = _by_gid(fig, f"{q}_{p}")
                np.testing.assert_array_equal(line.get_xdata(), md[f"T_K_{p}"])
                np.testing.assert_array_equal(line.get_ydata(), md[f"{q}_{p}"])
                segs = _by_gid(fig, f"{q}_err_{p}").get_segments()
                half = np.array([abs(s[1, 1] - s[0, 1]) / 2 for s in segs])
                # (y + e) - (y - e) loses digits next to U ~ -6900 meV: 1e-9 is ample
                np.testing.assert_allclose(half, md[f"{q}_err_{p}"], rtol=0, atol=1e-9)
            line = _by_gid(fig, f"Svib_{p}")
            np.testing.assert_array_equal(line.get_ydata(), md[f"Svib_{p}"])
            line = _by_gid(fig, f"D_Li_{p}")
            np.testing.assert_array_equal(line.get_xdata(), md[f"T_K_D_{p}"])
            np.testing.assert_array_equal(line.get_ydata(), md[f"D_Li_{p}"])
            line = _by_gid(fig, f"reoriented_{p}")
            np.testing.assert_array_equal(line.get_xdata(), md[f"T_K_reoriented_{p}"])
            np.testing.assert_array_equal(line.get_ydata(), md[f"reoriented_{p}"])
            assert line.get_marker() == lsm.MK[p] and to_rgba(line.get_color()) == to_rgba(lsm.COL[p])
        assert _by_gid(fig, "axes_D_Li").get_yscale() == "log"
        assert _by_gid(fig, "axes_D_Li").get_ylim() == pytest.approx((1e-8, 2e-4))
        for k, t in enumerate(md["gr_T_K"].tolist()):
            line = _by_gid(fig, f"g_PP_{t}K")
            np.testing.assert_array_equal(line.get_xdata(), md["r_A"])
            np.testing.assert_array_equal(line.get_ydata(), md["g_PP"][k])
        assert _by_gid(fig, "axes_g_PP").get_xlim() == (4, 8)
        leg = _by_gid(fig, "legend_e")
        assert [x.get_text() for x in leg.get_texts()] == [f"{t} K" for t in md["gr_T_K"]]
        assert leg._ncols == 3
        af = _by_gid(fig, "axes_reoriented")
        assert af.get_ylim() == (-3, 68) and list(af.get_yticks()) == [0, 32, 64]
        assert sorted(a.get_gid() for a in fig.axes) == sorted(
            ["axes_U", "axes_V", "axes_Svib", "axes_D_Li", "axes_g_PP", "axes_reoriented"])
        assert all(a.get_visible() for a in fig.axes)
        assert [_by_gid(fig, f"letter_{x}").get_text() for x in "abcdef"] == list("abcdef")
        matplotlib.pyplot.close(fig)


def _render_rgba(draw):
    with ps.figure_style():
        fig = draw()
        fig.set_dpi(60)
        fig.canvas.draw()
        px = np.asarray(fig.canvas.buffer_rgba()).copy()
    matplotlib.pyplot.close(fig)
    return px


def test_committed_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    """A figure drawn before and after the two pages renders to the same pixels, and
    mathtext's constants and the rcParams are back."""
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                dict(matplotlib.rcParams))

    def other():
        fig, ax = matplotlib.pyplot.subplots(figsize=(3, 2))
        ax.plot([300, 500, 800], [0.01, 0.02, 0.03])
        ax.set_xlabel(r"$S_\mathrm{config}$ [cm$^2$/s]")
        return fig

    before_px, before = _render_rgba(other), state()
    for d in DIRS:
        _load(d).draw(tmp_path / d)
        assert state() == before, d
    np.testing.assert_array_equal(_render_rgba(other), before_px)


# ------------------------------------------------------------------ arrays
#: sha256 of each committed array. A legitimate change of a file updates its pin.
ARRAYS_SHA256 = {
    "si/lps_sconfig/si_lps_sconfig.npz":
        "0c52925349771197c99bb00a27329921a88304152cdb44da7ddcea97d04bd55c",
    "si/lps_md/si_lps_md.npz":
        "e3f9f620c2b7ee06f18ab293b86f2cefc2194ba9ec2d06d28126adf1e5e3a0f5",
}


def test_committed_arrays_are_the_pinned_ones():
    """Each committed npz, byte for byte."""
    for rel, sha in ARRAYS_SHA256.items():
        folder, name = rel.rsplit("/", 1)
        got = hashlib.sha256((FIGURES / folder / "figdata" / name).read_bytes()).hexdigest()
        assert got == sha, rel


def test_committed_no_array_carries_a_path_or_a_name():
    for d in DIRS:
        for key, a in _npz(d).items():
            assert a.dtype.kind in "if", (d, key, a.dtype)
            assert "/" not in key and key.isascii()
