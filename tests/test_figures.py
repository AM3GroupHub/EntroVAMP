"""figures/: the contract every figure keeps, the notebook, and each figure's numbers.

Each figure or table the paper draws with code is a directory ``figures/<dir>/`` holding
``figdata/`` (the arrays it shows, with a provenance note) and ``draw.py`` (draws them and
saves). A ``draw.py`` reads its own ``figdata/`` and, where the provenance note names one,
a value an experiment pins in its ``expected/*.json`` instead of a copy of it
(``docs/figures.md`` lists those reads and what a ``draw.py`` computes as it draws).
This file checks

* the contract, on every ``draw.py``: a one-line docstring naming the figure, a ``draw``
  function, exactly one of ``REFERENCE`` (the manuscript's file(s) it maps onto) and
  ``EARLIER_VERSION_OF`` (the current artifact a directory under ``earlier/`` precedes), a
  ``figdata/`` with a provenance note, and nothing else in the directory;
* that ``figures/common/paper.py`` lists every figure and table of the manuscript, that
  the directories it names are exactly the ones on disk, that each artifact not drawn
  here carries its reason and a short title, and that ``figures/README.md`` tabulates
  every drawn one with its title;
* the notebook: committed EXECUTED, as one run of every cell in order (its stored
  outputs are the pictures a reader sees without running anything), and it EXECUTES
  again here. Without the second half, "run it and you reproduce every figure" is an
  assertion rather than a check;
* ``figures/reference/``: the paper's file of every figure artifact, copied from the
  manuscript at ``paper.REFERENCE_READ`` (``tests/figures/test_paper_numbering.py`` holds the
  copies to the manuscript's checkout where it is available);
* each figure's arithmetic and the drawing decisions a reviewer would otherwise "fix",
  carried from ``tests/test_paper_figures.py`` when ``figures/panels.py`` was split into
  the per-figure ``draw.py`` files.

A figure is compared with the paper's file in ``figures/reference/``, which its
``REFERENCE`` names; ``docs/figures.md`` says how close each drawing comes.

On executing the notebook: ``nbformat``, ``nbclient`` and ``nbconvert`` are NOT installed in
this environment, and installing them would pull a kernel stack (jupyter_client, pyzmq)
into an environment a live campaign shares. So the code cells are extracted and executed
in order, in one namespace, with the notebook's own directory as the working directory,
which is what a kernel does. What that does not check is cell metadata, magics and
display hooks; the notebook uses none but ``IPython.display``, which the executor stands
in for (it records each table's Markdown, which is compared with the stored one).
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIGURES = REPO / "figures"
COMMON = FIGURES / "common"
NOTEBOOK = FIGURES / "paper_figures.ipynb"
README = FIGURES / "README.md"


def _paper():
    spec = importlib.util.spec_from_file_location("figures_common_paper", COMMON / "paper.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # a dataclass looks its module up while it is built
    spec.loader.exec_module(mod)
    return mod


PAPER = _paper()
#: every figures/<dir>/draw.py, <dir> relative to figures/ ("fig2_toy_agi", "si/alanine",
#: "earlier/<name>"): the top level and the groups si/ and earlier/
DIRS = PAPER.directories_on_disk()
DRAWS = [FIGURES / d / "draw.py" for d in DIRS]


def _fig(directory: str):
    """Import ``figures/<directory>/draw.py`` without drawing anything."""
    return PAPER.load(directory)


def _source(directory: str) -> str:
    return (FIGURES / directory / "draw.py").read_text()


def _outputs(mod, directory: str) -> list[str]:
    """The files ``draw`` writes: REFERENCE's keys for a figure of the paper, and
    ``earlier_<name>.pdf`` for an earlier version (``earlier/<name>``), which maps onto no
    file of the paper."""
    return (sorted(mod.REFERENCE) if hasattr(mod, "REFERENCE")
            else [directory.replace("/", "_") + ".pdf"])


# ---------------------------------------------------------------------------
# the contract
# ---------------------------------------------------------------------------

def test_there_are_figures_to_check():
    """A parametrize over an empty glob would skip; this says so instead."""
    assert DRAWS, "no figures/<dir>/draw.py found"
    assert (COMMON / "paperstyle.py").is_file() and (COMMON / "paper.py").is_file()
    assert NOTEBOOK.is_file() and README.is_file()


@pytest.mark.parametrize("draw_py", DRAWS, ids=lambda p: p.parent.relative_to(FIGURES).as_posix())
def test_draw_contract(draw_py):
    """One-line docstring, draw(), exactly one of REFERENCE (the manuscript's file it draws)
    and EARLIER_VERSION_OF (the current artifact it is an earlier version of), figdata/
    with its provenance note, and nothing else in the directory."""
    name = draw_py.parent.relative_to(FIGURES).as_posix()
    mod = _fig(name)
    doc = (mod.__doc__ or "").strip()
    assert doc and "\n" not in doc, "draw.py needs a one-line docstring naming the figure"
    assert callable(getattr(mod, "draw", None)), "draw.py needs draw(out)"
    has_ref, has_earlier = hasattr(mod, "REFERENCE"), hasattr(mod, "EARLIER_VERSION_OF")
    assert has_ref != has_earlier, "exactly one of REFERENCE and EARLIER_VERSION_OF"
    if has_ref:
        assert mod.REFERENCE and all(isinstance(k, str) and v for k, v in mod.REFERENCE.items()), \
            "REFERENCE maps every file draw() writes onto the manuscript's file"
        assert not name.startswith("earlier/")
    else:
        assert name.startswith("earlier/"), "an earlier version lives under earlier/"
        assert doc.startswith("Earlier version of "), doc
        listed = {e.directory: e for e in PAPER.EARLIER}
        assert mod.EARLIER_VERSION_OF.startswith(listed[name].of + " ("), mod.EARLIER_VERSION_OF
    figdata = draw_py.parent / "figdata"
    assert figdata.is_dir(), "the arrays a figure shows live in its figdata/"
    assert (figdata / "provenance.md").is_file(), \
        "figdata/provenance.md says where every array came from"
    assert sorted(p.name for p in draw_py.parent.iterdir()
                  if p.name != "__pycache__") == ["draw.py", "figdata"]


@pytest.mark.parametrize("draw_py", DRAWS, ids=lambda p: p.parent.relative_to(FIGURES).as_posix())
def test_figdata_note_is_short(draw_py):
    """figdata/provenance.md is a short note kept by hand: at most six lines, with no
    digest and no date."""
    text = (draw_py.parent / "figdata" / "provenance.md").read_text()
    assert 0 < len(text.strip().splitlines()) <= 6
    assert not re.search(r"\b[0-9a-f]{40,64}\b", text), "no digest in the note"
    assert not re.search(r"\b20\d\d-\d\d-\d\d\b", text), "no date in the note"


@pytest.mark.parametrize("draw_py", DRAWS, ids=lambda p: p.parent.relative_to(FIGURES).as_posix())
def test_draw_writes_exactly_its_reference_files(draw_py, tmp_path):
    """draw(out) writes its files (REFERENCE's, or earlier_<name>.pdf for an earlier
    version) into out, and nothing else."""
    name = draw_py.parent.relative_to(FIGURES).as_posix()
    mod = _fig(name)
    want = _outputs(mod, name)
    written = mod.draw(tmp_path)
    assert sorted(p.name for p in written) == want
    assert all(p.parent == tmp_path and p.is_file() and p.stat().st_size for p in written)
    assert sorted(p.name for p in tmp_path.iterdir()) == want


def test_drawing_leaves_matplotlib_as_it_found_it(tmp_path):
    """use_arial tightens mathtext's module constants for the paper's sub- and
    superscripts; draw() must put them, and the rcParams, back."""
    import matplotlib._mathtext as mathtext

    def state():
        base = mathtext.FontConstantsBase
        return (mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta,
                matplotlib.rcParams["font.size"], matplotlib.rcParams["axes.linewidth"])

    before = state()
    for directory in ("si/agi_ksel", "fig3_lps"):
        _fig(directory).draw(tmp_path / directory)
        assert state() == before, directory


def test_no_mathtext_layout_survives_the_tightened_constants(tmp_path):
    """mathtext's layout cache is keyed on the string, dpi and font, not on the module
    constants: a string laid out inside an Arial figure (in DejaVu Sans when Arial is
    absent, the same font as a plain plot's) must not be reused after it."""
    from matplotlib.font_manager import FontProperties
    from matplotlib.mathtext import MathTextParser

    sys.path.insert(0, str(COMMON))
    import paperstyle as ps

    parser = MathTextParser("agg")
    prop = FontProperties(family="DejaVu Sans", size=8)
    text = r"$S_\mathrm{config}^{x}$"

    def layout():
        r = parser.parse(text, dpi=100, prop=prop)
        return r.width, r.height, r.depth

    plain = layout()
    with ps.figure_style():
        ps.use_arial(8.0)
        tight = layout()
    assert tight != plain, "the tightened constants must change this layout at all"
    assert layout() == plain, "a layout made under the tightened constants was reused"
    # and a figure drawn by draw() leaves no tightened layout behind either
    _fig("si/agi_hongliu").draw(tmp_path)
    assert layout() == plain


def test_a_missing_figures_extra_is_named_in_one_line(monkeypatch):
    """Without pypdf, paperstyle.figures_extra stops with one line naming the caller and
    the extra, not a bare ModuleNotFoundError."""
    sys.path.insert(0, str(COMMON))
    import paperstyle as ps

    monkeypatch.setitem(sys.modules, "pypdf", None)          # import pypdf now fails
    with pytest.raises(ImportError) as err:
        ps.figures_extra("pypdf", "this test")
    msg = str(err.value)
    assert "\n" not in msg and msg.startswith("this test needs pypdf, which the figures extra")
    assert '".[figures]"' in msg


def test_a_saved_pdf_is_the_same_bytes_at_another_time(tmp_path, monkeypatch):
    """paperstyle.save writes no CreationDate: without SOURCE_DATE_EPOCH, a figure saved
    twice, a day apart on the patched clock, is the same bytes."""
    from datetime import datetime

    import matplotlib.backends.backend_pdf as backend_pdf
    import matplotlib.pyplot as plt
    sys.path.insert(0, str(COMMON))
    import paperstyle as ps

    class Clock(datetime):
        seconds = 946684800

        @classmethod
        def today(cls):
            cls.seconds += 86400
            return cls.fromtimestamp(cls.seconds)

    monkeypatch.delenv("SOURCE_DATE_EPOCH", raising=False)
    monkeypatch.setattr(backend_pdf, "datetime", Clock)

    def figure():
        fig, ax = plt.subplots(figsize=(1.0, 1.0))
        ax.plot([0, 1], [0, 1])
        return fig

    def plain(name):
        fig = figure()
        fig.savefig(tmp_path / name)
        plt.close(fig)
        return (tmp_path / name).read_bytes()

    assert plain("a.pdf") != plain("b.pdf"), "the patched clock does not reach the PDF"
    assert (ps.save(figure(), tmp_path / "c.pdf").read_bytes()
            == ps.save(figure(), tmp_path / "d.pdf").read_bytes())


def _page_after_arial(directory: str, out: Path) -> bytes:
    """A page drawn while an Arial figure's style has leaked: use_arial() called outside
    any draw(), its tightened mathtext constants still set when the page is drawn."""
    sys.path.insert(0, str(COMMON))
    import paperstyle as ps
    with ps.figure_style():
        ps.use_arial(8.0)
        (pdf,) = _fig(directory).draw(out)
    return pdf.read_bytes()


#: One page per style module of the Li3PS4 pages (lps_sconfig_md, lps_timescales_potential,
#: lps_fig3), all set through paperstyle.use_li3ps4. Each has sub- or superscript
#: mathtext, which is what the leaked constants move: si/lps_timescales
#: ($g_\mathrm{Li}(E)$) for lps_timescales_potential, not si/lps_potential, whose labels
#: have none, so its page is the same with or without the reset.
LI3PS4_PAGES = ("si/lps_sconfig", "si/lps_timescales", "si/lps_directsum")


@pytest.mark.parametrize("directory", LI3PS4_PAGES)
def test_a_li3ps4_page_is_the_same_after_an_arial_figure(directory, tmp_path, monkeypatch):
    """The Li3PS4 pages start from matplotlib's defaults, mathtext constants included
    (paperstyle.reset_mathtext): drawn after an Arial figure's style, a page is byte for
    byte the page drawn clean (SOURCE_DATE_EPOCH fixes the PDF's date)."""
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    (clean,) = _fig(directory).draw(tmp_path / "clean")
    assert _page_after_arial(directory, tmp_path / "after") == clean.read_bytes()


@pytest.mark.parametrize("directory", LI3PS4_PAGES)
def test_the_li3ps4_leak_test_fails_without_the_reset(directory, tmp_path, monkeypatch):
    """MUTATION: with reset_mathtext a no-op, the page drawn after an Arial figure is not
    the clean page, so the test above would fail, on each of its pages."""
    sys.path.insert(0, str(COMMON))
    import paperstyle as ps
    monkeypatch.setenv("SOURCE_DATE_EPOCH", "0")
    (clean,) = _fig(directory).draw(tmp_path / "clean")
    monkeypatch.setattr(ps, "reset_mathtext", lambda: None)
    assert _page_after_arial(directory, tmp_path / "after") != clean.read_bytes()


def test_no_li3ps4_style_reaches_into_paperstyles_private_names():
    """The style modules call paperstyle's public reset, not its private constants."""
    for name in ("lps_sconfig_md.py", "lps_timescales_potential.py", "lps_fig3.py"):
        text = (COMMON / name).read_text()
        assert "ps._" not in text and "use_li3ps4(" in text, name


def test_a_font_fallback_prints_one_line(monkeypatch, capsys):
    """Without Arial a figure is drawn in DejaVu Sans; the user is told once, on stderr."""
    sys.path.insert(0, str(COMMON))
    import paperstyle as ps

    monkeypatch.setattr(ps, "arial_available", lambda: False)
    monkeypatch.setattr(ps, "_SAID", set())
    with ps.figure_style():
        assert ps.use_arial(8.0) == "DejaVu Sans"
        ps.use_arial(7.0)
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "Arial not found, drawing in DejaVu Sans" in err[0]
    assert ps.FONT_DIR_VARIABLE in err[0]
    monkeypatch.setattr(ps, "arial_available", lambda: True)
    with ps.figure_style():
        assert ps.use_arial(8.0) == "Arial"
    assert capsys.readouterr().err == ""


def test_every_directory_is_an_artifact_of_the_paper_and_back():
    """common/paper.py and the directories on disk name the same set: each directory is
    either an artifact's or an earlier version's, never both; each earlier version names
    an artifact that is not drawn here and that names it back."""
    on_disk = set(DIRS)
    listed = [a.directory for a in PAPER.ARTIFACTS if a.directory]
    earlier = [e.directory for e in PAPER.EARLIER]
    assert len(listed + earlier) == len(set(listed + earlier)), "a directory is listed twice"
    assert set(listed) | set(earlier) == on_disk
    by_name = {a.name: a for a in PAPER.ARTIFACTS}
    for e in PAPER.EARLIER:
        a = by_name[e.of]
        assert a.directory is None and a.earlier == e.directory, e
        assert e.differs.strip()
    assert {a.earlier for a in PAPER.ARTIFACTS if a.earlier} == set(earlier)
    # readme/: the top README's image, Fig. 1 rasterised (docs/figures.md)
    assert {p.name for p in FIGURES.iterdir() if p.is_dir()} - on_disk <= {
        "common", "out", "reference", "readme", "__pycache__", *PAPER.GROUPS}, \
        "a directory of figures/ that draws nothing"
    for group in PAPER.GROUPS:
        if not (FIGURES / group).is_dir():         # a group with no directory today
            continue
        inside = {f"{group}/{p.name}" for p in (FIGURES / group).iterdir()
                  if p.is_dir() and p.name != "__pycache__"}
        assert inside <= on_disk, f"a directory of figures/{group}/ that draws nothing"
        assert not [p for p in (FIGURES / group).iterdir() if p.is_file()], group
    # every Supplementary artifact is under si/ and nothing else is; earlier versions
    # under earlier/; the main text and Extended Data at the top
    for a in PAPER.drawn():
        supplementary = " S" in a.name
        assert a.directory.startswith("si/") == supplementary, a
        assert "/" not in a.directory or supplementary, a
        # named by content: no S number in a directory name
        assert not re.search(r"(^|/)(s|fig_?s|tab_?s)\d", a.directory), a
    assert all(e.directory.startswith("earlier/") for e in PAPER.EARLIER)


def test_reference_and_inventory_agree():
    """A draw.py's REFERENCE names its own artifact's file and no artifact that
    common/paper.py lists as not drawn here."""
    for a in PAPER.drawn():
        targets = " ".join(_fig(a.directory).REFERENCE.values())
        assert a.paper_file in targets, (a.name, targets)
        for other in PAPER.not_drawn():
            assert other.label not in targets, (a.name, other.label)


def test_every_artifact_not_drawn_says_why():
    names = [a.name for a in PAPER.ARTIFACTS]
    assert len(names) == len(set(names))
    for a in PAPER.not_drawn():
        assert a.why_not.strip(), f"{a.name} is neither drawn nor explained"
        assert not a.note, f"{a.name}: a note describes a drawing, and it has none"
    for a in PAPER.drawn():
        assert not a.why_not, f"{a.name} is drawn and also says why it is not"


def test_the_inventory_is_the_manuscripts():
    """Every figure and table label of the manuscript at paper.MANUSCRIPT_READ, once.
    Listed rather than parsed: the manuscript is not in this repository. The opt-in
    tests/figures/test_paper_numbering.py parses it where its checkout is available."""
    labels = [a.label for a in PAPER.ARTIFACTS]
    assert labels == [
        "fig:pipeline", "fig:toy_agi", "fig:lps_stability", "fig:agi_es",
        "fig:workflow", "edfig:agi_sd_gallery_gnn", "edfig:agi_es_latent",
        "tab:notation", "tab:md", "fig:Ag_msd", "tab:si_lps_dft", "fig:si_lps_potential",
        "fig:si_lps_md",
        "tab:windows", "tab:frames", "fig:alanine", "fig:agi_ksel", "fig:si_lps_nstates",
        "fig:si_lps_lagscan_gamma", "fig:si_lps_lagscan_beta", "fig:si_lps_lagscan_alpha",
        "tab:es", "tab:es_products", "fig:agi_hongliu",
        "tab:agi_entropy", "fig:si_lps_sconfig", "fig:si_lps_mscan", "fig:si_lps_sitemap",
        "fig:si_lps_timescales", "tab:si_lps_ref", "fig:si_lps_t0scan",
        "fig:si_lps_directsum"]


def readme_rows(drawn) -> list[str]:
    """The README's table rows, from paper.py: one per drawn artifact in the paper's order,
    number | title | folder. Consecutive artifacts of one kind whose titles share the part
    before ", " share a row: "Figs. S5–S6 | Number of states, AgI / Li3PS4 | `a`, `b`". One
    kind is one series: "Fig. 4" and "Fig. S1" are not, nor are a figure and a table."""
    def kind(a):
        series, number = a.name.rsplit(" ", 1)
        return series, number.startswith("S")

    def head(a):
        return a.title.split(", ", 1)[0] if ", " in a.title else None

    groups: list[list] = []
    for a in drawn:
        g = groups[-1] if groups else None
        if g and head(a) and head(a) == head(g[0]) and kind(a) == kind(g[0]):
            g.append(a)
        else:
            groups.append([a])
    rows = []
    for g in groups:
        if len(g) == 1:
            name, title = g[0].name, g[0].title
        else:
            plural = {"Fig.": "Figs.", "Table": "Tables",
                      "Extended Data Fig.": "Extended Data Figs."}[kind(g[0])[0]]
            name = f"{plural} {g[0].name.split()[-1]}–{g[-1].name.split()[-1]}"
            title = head(g[0]) + ", " + " / ".join(a.title.split(", ", 1)[1] for a in g)
        folders = ", ".join(f"`{a.directory}`" for a in g)
        rows.append(f"| {name} | {title} | {folders} |")
    return rows


def test_every_artifact_has_a_short_title():
    for a in PAPER.ARTIFACTS:
        assert a.title and len(a.title) <= 45, (a.name, a.title)
        assert a.title.count(", ") <= 1, (a.name, a.title)


def test_the_readme_tabulates_every_drawn_artifact():
    """The README's table is paper.py's drawn artifacts, row for row: number, title and
    folder, in the paper's order; nothing else is a row."""
    text = README.read_text()
    table = [ln for ln in text.splitlines() if ln.startswith("| ")][1:]   # less the header
    assert table == readme_rows(PAPER.drawn()), "\n".join(table)
    for a in PAPER.drawn():
        assert f"`{a.directory}`" in text, a.directory
    assert len(PAPER.drawn()) == 25 and len(PAPER.ARTIFACTS) == 32
    # the line after the table names what is not drawn, from paper.py
    figs = [a.name.split()[-1] for a in PAPER.not_drawn() if a.is_figure]
    tabs = [a.name.split()[-1] for a in PAPER.not_drawn() if not a.is_figure]
    assert figs == ["1", "5"] and tabs == [f"S{i}" for i in range(1, 6)], (figs, tabs)
    assert (f"Not drawn: Figs. {figs[0]} and {figs[1]}, schematics; Tables {tabs[0]} to "
            f"{tabs[-1]}, notation, settings and DFT energies typed in the paper.") in text
    # earlier versions, when there are any, have a block of their own after the paper's
    # table; with none, the README has no such block (no empty section)
    head, _, block = text.partition("## Earlier versions")
    assert bool(block) == bool(PAPER.EARLIER), "a block for the earlier versions iff any"
    for e in PAPER.EARLIER:
        assert f"`{e.directory}`" in block and f"`{e.directory}`" not in head
    # the line that keeps this tree from being confused with a model's diagnostics
    assert "entrovamp diagnose" in (REPO / "docs" / "figures.md").read_text()


def test_a_wrong_readme_row_is_caught():
    """MUTATION: a title, a folder or a number changed in paper.py, or two rows swapped,
    no longer matches the README."""
    import dataclasses
    text = README.read_text()
    table = [ln for ln in text.splitlines() if ln.startswith("| ")][1:]
    drawn = PAPER.drawn()
    for field, value in (("title", "Something else"), ("directory", "si/other"),
                         ("name", "Fig. S99")):
        for i in (0, 9, len(drawn) - 1):
            moved = list(drawn)
            moved[i] = dataclasses.replace(drawn[i], **{field: value})
            assert readme_rows(moved) != table, (field, i)
    assert readme_rows(drawn[1:] + drawn[:1]) != table
    # the merge rule: two Extended Data figures with one head share a row; a main-text and
    # a Supplementary figure with one head do not
    by = {a.name: a for a in drawn}
    ed = [dataclasses.replace(by[f"Extended Data Fig. {i}"], title=f"Same head, part {i}")
          for i in (1, 2)]
    assert readme_rows(ed) == ["| Extended Data Figs. 1–2 | Same head, part 1 / part 2 | "
                               "`ed1_sd_gallery`, `ed2_agi_es_latent` |"]
    mixed = [dataclasses.replace(by[n], title=f"Same head, {n}") for n in ("Fig. 4", "Fig. S1")]
    assert len(readme_rows(mixed)) == 2


def test_the_readme_says_how_many_artifacts_are_drawn():
    """The README's first promise, "every figure and table this repository draws, N of the
    manuscript's M", with N and M from common/paper.py: a port that draws one more changes
    the number there, and nothing else."""
    text = " ".join(README.read_text().split())
    phrase = (f"Every figure and table this repository draws, {len(PAPER.drawn())} of the "
              f"manuscript's {len(PAPER.ARTIFACTS)},")
    assert phrase in text, phrase


def test_fig1_records_that_it_is_drawn_by_hand():
    """The one artifact that is not reproducible from data, and never will be: a schematic
    drawn in Figma (docs/figures.md, "Layout"). The Figma file's key is a private link and
    stays out of the documents."""
    text = (REPO / "docs" / "figures.md").read_text()
    flat = " ".join(text.split())
    assert "drawn by hand in Figma, with no script" in flat
    assert "WYmza3x7Bzccbekc2suglC" not in text + README.read_text()
    assert "Figs. 1 and 5, schematics" in README.read_text()
    fig1 = [a for a in PAPER.ARTIFACTS if a.label == "fig:pipeline"][0]
    assert fig1.directory is None and "Figma" in fig1.why_not


def test_the_figure_code_reads_only_figdata_and_expected():
    """The contract's token list, on the actual files. Imported from the contract test
    rather than copied: a hand-copied duplicate drifts."""
    from test_experiment_contract import FORBIDDEN_IN_FIGURES

    for path in DRAWS + sorted(COMMON.glob("*.py")) + [NOTEBOOK]:
        text = path.read_text()
        for token in FORBIDDEN_IN_FIGURES:
            assert token not in text, f"{path.relative_to(FIGURES)}: {token}"


def test_the_outputs_are_not_committed():
    """figures/out/ is a product of the draw.py files, never a source (ignored as a
    symlink too: the pattern has no trailing slash)."""
    gitignore = (REPO / ".gitignore").read_text().splitlines()
    assert "/figures/out" in gitignore or "figures/out" in gitignore


# ---------------------------------------------------------------------------
# figures/reference/: the paper's files
# ---------------------------------------------------------------------------

def test_every_figure_of_the_paper_has_its_reference_file():
    """figures/reference/ holds the paper's file of every figure artifact (main, Extended
    Data, Supplementary, the schematics and the figures not drawn here included), at the
    path paper_file names, and nothing else."""
    want = {a.paper_file for a in PAPER.figures()}
    assert len(want) == len(PAPER.figures()), "two artifacts name one file"
    have = {p.relative_to(PAPER.REFERENCE).as_posix()
            for p in PAPER.REFERENCE.rglob("*") if p.is_file()}
    assert have == want, (sorted(want - have), sorted(have - want))
    for a in PAPER.figures():
        assert a.reference.read_bytes()[:5] == b"%PDF-", a.name


def test_the_reference_files_stay_small():
    """No cap was set for the paper's files before they were copied in (2026-11-17,
    4.9 MB in 21 PDFs, the largest 0.82 MB); the figdata/ per-file cap applies to each, and
    the whole folder stays under 10 MB."""
    from test_experiment_contract import MAX_FIGDATA_FILE
    files = [p for p in PAPER.REFERENCE.rglob("*") if p.is_file()]
    assert all(p.stat().st_size <= MAX_FIGDATA_FILE for p in files)
    assert sum(p.stat().st_size for p in files) <= 10 * 1024 * 1024


def test_reference_names_a_reference_file():
    """Every draw.py's REFERENCE value that names a PDF names a file of figures/reference/,
    and an earlier version's EARLIER_VERSION_OF names its artifact's."""
    for d in DIRS:
        mod = _fig(d)
        if hasattr(mod, "REFERENCE"):
            for target in mod.REFERENCE.values():
                if target.endswith(".pdf"):
                    assert (PAPER.REFERENCE / target).is_file(), (d, target)
        else:
            of = {e.directory: e.of for e in PAPER.EARLIER}[d]
            artifact = {a.name: a for a in PAPER.ARTIFACTS}[of]
            assert f"{artifact.paper_file})" in mod.EARLIER_VERSION_OF, d


# ---------------------------------------------------------------------------
# the notebook
# ---------------------------------------------------------------------------

def _notebook() -> dict:
    return json.loads(NOTEBOOK.read_text())


_DRAW_CALL = re.compile(r'(?<![\w.])draw\("([a-z0-9_/]+)"\)')


def test_the_notebook_is_committed_as_one_clean_run():
    """Committed executed, as the authors chose and the model repository has it: every code
    cell run once, in order, its outputs stored, none an error, no machine path among
    them, and the file under the contract's cap (tests/experiments/test_experiment_contract.py)."""
    from test_experiment_contract import check_figures_tree
    cells = _notebook()["cells"]
    code = [c for c in cells if c["cell_type"] == "code"]
    assert [c["execution_count"] for c in code] == list(range(1, len(code) + 1))
    problems = [p for p in check_figures_tree(FIGURES) if "paper_figures.ipynb" in p]
    assert not problems, problems
    shown = [o for c in code for o in c["outputs"]
             if o["output_type"] == "display_data" and "image/png" in o.get("data", {})]
    drawn_pdfs = sum(1 for d in [a.directory for a in PAPER.drawn()]
                     + [e.directory for e in PAPER.EARLIER]
                     for name in _outputs(_fig(d), d) if name.endswith(".pdf"))
    schematics = sum(1 for a in PAPER.not_drawn() if "schematic" in a.why_not)
    assert len(shown) == drawn_pdfs + schematics, (len(shown), drawn_pdfs, schematics)


def test_the_notebook_draws_every_figure_in_the_papers_order():
    """One draw() per drawn directory, in the order of common/paper.py, then the earlier
    versions, if any, after a heading of their own (no such heading when there are none)."""
    cells = _notebook()["cells"]
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    loads = _DRAW_CALL.findall(code)
    assert loads == ([a.directory for a in PAPER.drawn()]
                     + [e.directory for e in PAPER.EARLIER])
    heads = [i for i, c in enumerate(cells) if c["cell_type"] == "markdown"
             and "".join(c["source"]).startswith("## Earlier versions, kept until the final "
                                                 "results are in")]
    assert len(heads) == (1 if PAPER.EARLIER else 0)
    if heads:
        later = "".join("".join(c["source"]) for c in cells[heads[0]:]
                        if c["cell_type"] == "code")
        assert _DRAW_CALL.findall(later) == [e.directory for e in PAPER.EARLIER]


def test_the_notebook_has_a_heading_for_every_artifact_in_order():
    """A markdown heading per artifact, its name and label as common/paper.py has them,
    in the paper's order; an artifact not drawn here says so in its heading, and a
    schematic is shown from figures/reference/ by the code cell after it."""
    cells = _notebook()["cells"]
    heads = []
    for i, c in enumerate(cells):
        first = "".join(c["source"]).splitlines()[0] if c["source"] else ""
        m = re.match(r"### (?:Earlier version of )?(.+?) \(`([^`]+)`", first)
        if c["cell_type"] == "markdown" and m:
            heads.append((i, m.group(1), m.group(2), first))
    current = [(name, label) for _, name, label, first in heads
               if not first.startswith("### Earlier version of ")]
    assert current == [(re.sub(r" \((?:commented out|removed)\)$", "", a.name), a.label)
                       for a in PAPER.ARTIFACTS]
    for (i, name, label, first), a in zip(
            [h for h in heads if not h[3].startswith("### Earlier")], PAPER.ARTIFACTS):
        if a.directory:
            assert "not drawn" not in first and "not ported" not in first, first
            continue
        assert "not drawn here" in first or "not ported yet" in first, first
        if "schematic" in a.why_not:
            nxt = "".join(cells[i + 1]["source"])
            assert cells[i + 1]["cell_type"] == "code" and \
                nxt == f'show_reference("{a.name}")', nxt


def test_the_notebook_says_what_it_cannot_draw():
    """Being explicit about what is not yet reproducible is the point of the exercise."""
    cells = _notebook()["cells"]
    markdown = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
    code = "".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    assert "paper.not_drawn()" in code, "the notebook prints the not-drawn list"
    assert "Fig. 1" in markdown and "Figma" in markdown
    assert "126" in markdown and "lps_sconfig.json" in markdown, (
        "the LPS ladder's 126 points have run and are pinned in "
        "experiments/entropy_lps/expected/lps_sconfig.json; the notebook must say so "
        "-- that ladder is this package's own re-derivation, NOT the figure's input")


def _stored_stdout(cell: dict) -> str:
    """What a code cell of the committed notebook printed to stdout, as stored."""
    return "".join("".join(o["text"]) if isinstance(o["text"], list) else o["text"]
                   for o in cell.get("outputs", [])
                   if o["output_type"] == "stream" and o.get("name") == "stdout")


def stale_cells(cells: list[dict], printed: dict[int, str]) -> list[str]:
    """The code cells whose stored stdout is not what running them printed now."""
    return [f"cell {i}: stored {_stored_stdout(c)[:120]!r}, now {printed[i][:120]!r}"
            for i, c in enumerate(cells)
            if c["cell_type"] == "code" and _stored_stdout(c) != printed[i]]


def _stored_markdown(cell: dict) -> list[str]:
    """The Markdown a code cell of the committed notebook displayed, as stored, in order."""
    return ["".join(o["data"]["text/markdown"]) for o in cell.get("outputs", [])
            if o["output_type"] == "display_data" and "text/markdown" in o.get("data", {})]


def stale_markdown(cells: list[dict], shown: dict[int, list[str]]) -> list[str]:
    """The code cells whose stored Markdown is not what running them displayed now, each
    with the first line that differs."""
    def first_difference(stored: list[str], now: list[str]) -> str:
        old, new = "\n".join(stored).splitlines(), "\n".join(now).splitlines()
        k = next((k for k, (a, b) in enumerate(zip(old, new)) if a != b), min(len(old), len(new)))
        line = (lambda ls: ls[k] if k < len(ls) else "<no line>")
        return f"line {k + 1}: stored {line(old)!r}, now {line(new)!r}"

    return [f"cell {i}: {first_difference(_stored_markdown(c), shown[i])}"
            for i, c in enumerate(cells)
            if c["cell_type"] == "code" and _stored_markdown(c) != shown[i]]


@pytest.fixture(scope="module")
def notebook_run():
    """Every code cell executed once, in order, as a kernel would but with a plain Python
    executor, without Arial, as on a bare clone: ``(started, {cell index: what it printed
    to stdout}, what all cells wrote to stderr, {cell index: the Markdown it
    displayed})``. IPython is not installed here: ``IPython.display`` is stood in for by
    a module whose ``display`` records each ``Markdown`` shown (a table, as a kernel
    stores it) and nothing else. pypdfium2 is stood in for by an empty module, so that
    the helper cell prints what it prints where the notebook was executed; after that
    cell it is set to None, so that no page is rendered (it is only used to show)."""
    import contextlib
    import io
    import types

    class Markdown:                                # IPython.display.Markdown's role
        def __init__(self, data):
            self.data = data

    displayed: list[str] = []
    ipython, ipython_display = types.ModuleType("IPython"), types.ModuleType("IPython.display")
    ipython_display.Markdown, ipython_display.Image = Markdown, object
    ipython_display.display = lambda obj: (displayed.append(obj.data)
                                           if isinstance(obj, Markdown) else None)
    ipython.display = ipython_display
    ipython.get_ipython, ipython.version_info = (lambda: None), (8, 24)   # what matplotlib asks of IPython

    sys.path.insert(0, str(COMMON))
    import paperstyle as ps

    cells = _notebook()["cells"]
    code = [(i, "".join(c["source"])) for i, c in enumerate(cells) if c["cell_type"] == "code"]
    assert code, "the notebook has no code cells"
    printed: dict[int, str] = {}
    shown: dict[int, list[str]] = {}
    err = io.StringIO()
    with pytest.MonkeyPatch.context() as mp:
        mp.chdir(FIGURES)
        mp.setattr(sys, "path", list(sys.path))
        mp.setitem(sys.modules, "pypdfium2", types.ModuleType("pypdfium2"))
        mp.setitem(sys.modules, "IPython", ipython)
        mp.setitem(sys.modules, "IPython.display", ipython_display)
        mp.delenv(ps.FONT_DIR_VARIABLE, raising=False)
        mp.setattr(ps, "arial_available", lambda: False)
        mp.setattr(ps, "_SAID", set())
        started = time.time()
        namespace: dict = {"__name__": "__main__"}
        for index, source in code:
            assert not any(line.lstrip().startswith(("!", "%")) for line in
                           source.splitlines()), (
                f"cell {index} uses a shell escape or a magic; this executor is plain "
                f"Python, and the notebook is written to need nothing more")
            out = io.StringIO()
            try:
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    exec(compile(source, f"paper_figures.ipynb cell {index}", "exec"),
                         namespace)
            except Exception as exc:                       # noqa: BLE001 -- report it
                pytest.fail(f"cell {index} raised {type(exc).__name__}: {exc}")
            printed[index] = out.getvalue()
            shown[index], displayed[:] = list(displayed), []
            if index == code[0][0]:                       # the helper cell
                namespace["pypdfium2"] = None
            matplotlib.pyplot.close("all")
    return started, printed, err.getvalue(), shown


def test_the_notebook_runs_top_to_bottom(notebook_run):
    """Every code cell runs; each font fallback is said once per missing family (Arial
    for the Arial figures; "Nimbus Sans or Arial" too for the Nimbus Sans pages, on a
    machine without Nimbus Sans), and stderr holds nothing else; every drawn directory's
    files appeared in out/<dir>/, and nothing else; and each cell prints what the
    committed notebook stores for it, so a figdata/ that changed under an un-rerun
    notebook fails here (the pictures are not compared, only the printed text and the
    Markdown of the tables)."""
    started, printed, err, shown = notebook_run
    lines = [ln for ln in err.splitlines() if ln.strip()]
    said = [ln for ln in lines if ln.startswith("figures: ")
            and " not found, drawing in DejaVu Sans " in ln]
    assert lines == said, err                          # nothing but fallback lines
    assert len(said) == len(set(said)), err            # each distinct line once
    wanted = [ln.removeprefix("figures: ").split(" not found")[0] for ln in said]
    assert "Arial" in wanted, err                      # Arial is absent in this run
    assert set(wanted) <= {"Arial", "Nimbus Sans or Arial"}, err

    out = FIGURES / "out"
    for directory in ([a.directory for a in PAPER.drawn()]
                      + [e.directory for e in PAPER.EARLIER]):
        mod = _fig(directory)
        folder = out / directory
        written = sorted(p.name for p in folder.iterdir()
                         if p.is_file() and p.stat().st_mtime >= started - 1)
        assert written == _outputs(mod, directory), (
            f"{directory}: the notebook wrote {written}")

    stale = stale_cells(_notebook()["cells"], printed)
    stale += stale_markdown(_notebook()["cells"], shown)
    assert not stale, ("the notebook's stored outputs are stale; rerun it top to bottom "
                       "(figures/README.md):\n  " + "\n  ".join(stale))
    tables = [i for i, c in enumerate(_notebook()["cells"]) if _stored_markdown(c)]
    assert len(tables) == sum(1 for a in PAPER.drawn() if not a.is_figure), tables


def test_a_stale_stored_output_is_caught(notebook_run):
    """MUTATION: one number changed in one stored output, and one printed line changed as
    a changed figdata/ would change it; each alone must be caught; and the same for the
    stored Markdown of a table."""
    import copy

    _, printed, _, shown = notebook_run
    cells = _notebook()["cells"]
    assert not stale_cells(cells, printed)
    i = next(i for i, c in enumerate(cells) if c["cell_type"] == "code"
             and 'draw("si/lps_md")' in "".join(c["source"]))
    mutated = copy.deepcopy(cells)
    stream = next(o for o in mutated[i]["outputs"] if o["output_type"] == "stream")
    text = "".join(stream["text"])
    assert "375 K" in text
    stream["text"] = text.replace("375 K", "400 K", 1)
    assert [s.split(":")[0] for s in stale_cells(mutated, printed)] == [f"cell {i}"]
    moved = {**printed, i: printed[i].replace("0.2647", "0.2648", 1)}
    assert printed[i] != moved[i]
    assert [s.split(":")[0] for s in stale_cells(cells, moved)] == [f"cell {i}"]

    assert not stale_markdown(cells, shown)
    j = next(j for j, c in enumerate(cells) if c["cell_type"] == "code"
             and 'draw("si/tab_agi_entropy")' in "".join(c["source"]))
    mutated = copy.deepcopy(cells)
    table = next(o for o in mutated[j]["outputs"] if o["output_type"] == "display_data")
    text = "".join(table["data"]["text/markdown"])
    assert "| 72.740 |" in text
    table["data"]["text/markdown"] = text.replace("| 72.740 |", "| 72.739 |", 1)
    assert [s.split(":")[0] for s in stale_markdown(mutated, shown)] == [f"cell {j}"]
    moved = {**shown, j: [m.replace("| 4.576 |", "| 4.575 |", 1) for m in shown[j]]}
    assert moved[j] != shown[j]
    assert [s.split(":")[0] for s in stale_markdown(cells, moved)] == [f"cell {j}"]


# ---------------------------------------------------------------------------
# what is not drawn
# ---------------------------------------------------------------------------

def test_the_lps_grid_writes_no_report_into_figures():
    """The Li3PS4 grid's values are pinned in experiments/entropy_lps/expected/
    lps_sconfig.json; if that changed, the notebook's count needs revisiting. This ladder
    is NOT what fig3_lps is drawn from (the reference tables)."""
    assert PAPER.lps_grid_points() == []


# ---------------------------------------------------------------------------
# si/agi_ksel: SI figure fig:agi_ksel
# ---------------------------------------------------------------------------

def test_agi_ksel_is_six_models_with_the_papers_k_and_one_more():
    ksel = _fig("si/agi_ksel")
    eig = ksel.eigenvalues()
    assert [(p, k) for _t, p, k in ksel.PHASES] == [("alpha", 5), ("hcp", 4), ("cubic", 5)]
    for _title, phase, k in ksel.PHASES:
        for kk in (k, k + 1):
            lags, e = eig[(phase, kk)]
            assert e.shape == (32, kk) and lags[0] == pytest.approx(0.3)
            assert np.allclose(e[:, 0], 1.0, atol=1e-6), "lambda_1 of a transition matrix is 1"
            assert np.all(np.diff(e, axis=1) <= 1e-12), "eigenvalues are stored descending"


def test_agi_ksel_says_what_its_caption_says():
    """The caption's numbers: the extra eigenvalue at the training lag is -0.24, -0.44 and
    -0.50, and the paper's models stay positive up to 10 ps and above -0.01 to 100 ps."""
    ksel = _fig("si/agi_ksel")
    eig = ksel.eigenvalues()
    for (_title, phase, k), extra in zip(ksel.PHASES, (-0.24, -0.44, -0.50)):
        assert round(float(eig[(phase, k + 1)][1][0, -1]), 2) == extra, phase
        lags, e = eig[(phase, k)]
        assert e[lags <= 10.0].min() > 0.0, phase
        assert e[lags <= 100.0].min() > -0.01, phase


# ---------------------------------------------------------------------------
# si/agi_hongliu: SI figure fig:agi_hongliu
# ---------------------------------------------------------------------------

def test_agi_hongliu_at_300_fs_is_the_tables_hong_liu_column():
    """The research scan's 0.3 ps value of each phase is the AgI entropy table's Hong-Liu
    column (its committed figdata), bit for bit."""
    hl = _fig("si/agi_hongliu")
    table = json.loads((FIGURES / "si" / "tab_agi_entropy" / "figdata"
                        / "tab_agi_entropy.json").read_text())["blocks"]["neighbor_count"]
    for phase in ("alpha", "hcp", "cubic"):
        d = hl.windows(phase)
        at = int(np.where(d["windows"] == 30)[0][0])
        assert d["S_config"][at] == table[phase]["S_config"], phase


def test_agi_hongliu_windows_distributions_and_reference_line():
    hl = _fig("si/agi_hongliu")
    for phase in ("alpha", "hcp", "cubic"):
        d = hl.windows(phase)
        assert list(d["windows"]) == [10, 30, 50, 100, 240, 500, 1000, 2000, 5000]
        for key in ("p_agag", "p_ii"):
            assert d[key].shape[0] == len(hl.SHOW)
            assert np.allclose(d[key].sum(1), 1.0, atol=1e-9), (phase, key)
    # the line the right-hand column is read against is the published per-atom S_config
    assert hl.entrovamp_s_config() == {"alpha": 4.958, "hcp": 0.356, "cubic": 0.5}


# ---------------------------------------------------------------------------
# fig2_toy_agi: Fig. 2 (fig:toy_agi)
# ---------------------------------------------------------------------------

def test_fig2_toy_model_says_what_the_text_says():
    """K = 3 is selected up to a training lag of 15 and one state is lost at 18, for all
    three seeds; adding a fourth state brings a negative eigenvalue; the most probable
    state follows the well along the segment drawn."""
    f2 = _fig("fig2_toy_agi")
    t = f2.toy()
    tau, sel = t["tau_train"], t["selected_K"]
    assert sel.shape == (3, len(tau)) and (sel == sel[0]).all()
    assert (sel[0][tau <= 15] == 3).all() and (sel[0][tau == 18] == 2).all()
    assert t["eig_K3"][:, 2].min() > 0 > t["eig_K4"][:, 3].min()
    assert (t["relabel"][t["state"]] == t["truth"]).mean() > 0.99
    assert len(t["truth"]) == 30_000 and float(t["dt"]) == 0.01
    # U(x) is the potential the text writes down, with the parameters stored beside it
    x = t["x"]
    u = t["quartic"] * x ** 4 - sum(d * np.exp(-(x - m) ** 2 / (2 * t["sigma"] ** 2))
                                    for m, d in zip(t["mu"], t["D"]))
    assert np.allclose(u, t["U_kT"])


def test_fig2_entropies_are_the_golden_tables_and_add_up_to_the_text():
    """Panels f and g draw the published per-atom values; the text quotes their sums."""
    f2 = _fig("fig2_toy_agi")
    s = f2.entropies()
    assert s["S_config"]["EntroVAMP"] == {"alpha": 4.958, "beta": 0.356, "gamma": 0.5}
    assert s["S_config"]["Hong–Liu"] == {"alpha": 3.258, "beta": 2.738, "gamma": 1.622}
    assert (s["expt"], s["expt_err"]) == (7.4, 0.5)
    for lo, d_vib, d_ev, d_hl in (("beta", 2.441, 7.043, 2.961), ("gamma", 2.940, 7.398, 4.576)):
        dv = s["S_vib"]["alpha"] - s["S_vib"][lo]
        assert dv == pytest.approx(d_vib, abs=5e-4)
        for meth, want in (("EntroVAMP", d_ev), ("Hong–Liu", d_hl)):
            dc = s["S_config"][meth]["alpha"] - s["S_config"][meth][lo]
            assert dv + dc == pytest.approx(want, abs=5e-4), (lo, meth)


def test_fig2_states_and_cells():
    f2 = _fig("fig2_toy_agi")
    d = f2.rdf()
    assert d["g_ag_state"].shape == (5, len(d["r"])) and float(d["kde_sigma"]) == 0.06
    assert sorted(f2.ORDER) == [0, 1, 2, 3, 4]
    from PIL import Image
    with np.load(FIGURES / "fig2_toy_agi" / "figdata" / "cells.npz") as z:
        px = int(z["embed_width_px"])
    for k in range(5):
        assert Image.open(FIGURES / "fig2_toy_agi" / "figdata" / f"cell_sigma{k}.png").width == px


# ---------------------------------------------------------------------------
# si/alanine: SI figure fig:alanine
# ---------------------------------------------------------------------------

def test_alanine_says_what_its_caption_says():
    """Four states numbered by population, 64.5, 32.5, 2.8 and 0.15 %, and the spectral
    gap between lambda_4 and lambda_5 of the K = 8 model."""
    ala = _fig("si/alanine")
    assert [round(p, 2) for p in ala.populations()] == [64.48, 32.53, 2.84, 0.15]
    lags, eig = ala.eigenvalues()
    assert eig.shape == (65, 8) and lags[0] == 1.0
    assert eig[0, 3] == pytest.approx(0.9558, abs=1e-4)
    assert eig[0, 4] == pytest.approx(0.5185, abs=1e-4)
    assert np.all(np.diff(eig, axis=1) <= 1e-12)


def test_alanine_free_energy_surface():
    """F is shifted to 0 at its minimum, NaN only where no frame fell, and the panel's
    0-12 kT range leaves the higher bins to the grey of the unsampled ground."""
    ala = _fig("si/alanine")
    F, phi, psi = ala.fes()
    assert F.shape == (100, 100) and float(F.min()) == 0.0
    assert phi[0] == pytest.approx(-178.2) and psi[-1] == pytest.approx(178.2)
    assert 0 < int(np.ma.getmaskarray(F).sum()) < 100 * 100
    with np.load(FIGURES / "si" / "alanine" / "figdata" / "fes.npz") as z:
        assert int(z["n_frames"]) == 750_000


def test_no_drawing_imports_the_package():
    """No draw.py imports the package."""
    for draw_py in FIGURES.rglob("draw.py"):
        assert "import entrovamp" not in draw_py.read_text() and \
            "from entrovamp" not in draw_py.read_text(), draw_py
