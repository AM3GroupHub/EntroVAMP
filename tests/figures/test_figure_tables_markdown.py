"""The tables the notebook draws, as Markdown: each table's ``markdown()`` prints the cells its .tex prints.

Bare clone (``test_committed_*``): for every table the notebook draws the body rows of the Markdown, cell for
cell, are the body rows of the LaTeX body ``draw()`` writes, its header rows are the
tabular's (any unit suffix stripped), and the tabular's block heads appear in it in order,
each cell through ``figures/common/markdown_table.text`` (the only rewriting: text-mode
markup, the en dash and the pipe); and that rewriting does what its docstring says.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
sys.path.insert(0, str(FIGURES / "common"))
import markdown_table  # noqa: E402
import paper  # noqa: E402

#: every table the notebook draws
TABLES = ("si/tab_es", "si/tab_es_products", "si/tab_agi_entropy", "si/tab_lps_ref")
#: the first cell of a tabular's header row
HEADS = {"Phase", "Polymorph", "Encoder"}
_SPAN = re.compile(r"^\\multicolumn\{\d+\}\{(?:[^{}]|\{\})*\}\{(.*)\}$")   # spec may hold @{}
_END = re.compile(r"^(.*) \\\\(?:\[[^\]]*\])?$")
_SEPARATOR = re.compile(r"\|(?:---\|)+")
#: a unit in parentheses at the end of a header label
_UNIT = re.compile(r"\s*\((?:J|\$\\mathrm\{J)[^()]*\)$")


def _tex(text: str) -> dict[str, list]:
    """A LaTeX body's header rows, body rows and block heads (a row of one spanning cell),
    each cell through ``markdown_table.text``, a cell spanning columns unwrapped."""
    out = {"header": [], "body": [], "heads": []}
    for line in text.splitlines():
        m = _END.match(line)
        if not m:
            continue
        cells = [markdown_table.text((_SPAN.match(c) or re.match(r"(.*)", c)).group(1))
                 for c in m.group(1).split(" & ")]
        if len(cells) == 1:
            out["heads"].append(cells[0])
        elif cells[0] in HEADS:
            out["header"].append(cells)
        else:
            out["body"].append(cells)
    return out


def _md(text: str) -> dict[str, list]:
    """The Markdown's header rows (a unit suffix stripped), body rows (trailing empty cells
    dropped) and block heads: a row of one cell, a header row's first cell when the row is
    no tabular's header, and a bold title's text."""
    lines, out = text.splitlines(), {"header": [], "body": [], "heads": []}
    for i, line in enumerate(lines):
        bold = re.match(r"^\*\*(.+?)\*\*", line)
        if bold:
            out["heads"].append(bold.group(1))
        if not line.startswith("|") or _SEPARATOR.fullmatch(line):
            continue
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if i + 1 < len(lines) and _SEPARATOR.fullmatch(lines[i + 1]):
            if cells[0] in HEADS:
                out["header"].append([_UNIT.sub("", c) for c in cells])
            else:
                out["heads"].append(cells[0])
            continue
        while cells and not cells[-1]:
            cells.pop()
        if len(cells) > 1:
            out["body"].append(cells)
        elif cells:
            out["heads"].append(cells[0])
    return out


def _mismatches(markdown: str, tex: str) -> list[str]:
    """What of the .tex the Markdown does not print as it is: body rows, header rows, and
    the block heads in order (titles of the Markdown's own may come between them)."""
    md, want = _md(markdown), _tex(tex)
    bad = [f"{k}: {md[k]} != {want[k]}" for k in ("body", "header") if md[k] != want[k]]
    heads = [h for h in md["heads"] if h in want["heads"]]
    if heads != want["heads"]:
        bad.append(f"heads: {md['heads']} do not hold {want['heads']} in order")
    return bad


@pytest.mark.parametrize("directory", TABLES)
def test_committed_markdown_cells_are_the_tex_cells(directory, tmp_path):
    mod = paper.load(directory)
    (tex,) = mod.draw(tmp_path)
    text = tex.read_text()
    assert _tex(text)["body"] and _tex(text)["header"], f"{directory}: nothing found in {tex.name}"
    assert _mismatches(mod.markdown(), text) == []


@pytest.mark.parametrize("directory", ["si/tab_es", "si/tab_agi_entropy", "si/tab_lps_ref"])
def test_committed_a_swapped_header_or_head_is_caught(directory, tmp_path):
    """MUTATION: two header labels swapped, and (where there are two) two block heads."""
    mod = paper.load(directory)
    (tex,) = mod.draw(tmp_path)
    text, md = tex.read_text(), mod.markdown()
    header = next(ln for i, ln in enumerate(md.splitlines())
                  if ln.startswith("|") and md.splitlines()[i + 1].startswith("|---")
                  and ln.split("|")[1].strip() in HEADS)
    cells = header.split("|")
    cells[2], cells[3] = cells[3], cells[2]
    assert any(m.startswith("header") for m in _mismatches(md.replace(header, "|".join(cells), 1),
                                                         text))
    heads = _tex(text)["heads"]
    if len(heads) >= 2:
        a, b = heads[-2], heads[-1]
        swapped = md.replace(a, "\0").replace(b, a).replace("\0", b)
        assert any(m.startswith("heads") for m in _mismatches(swapped, text))


def test_committed_every_table_of_the_notebook_has_markdown():
    """The tables are the drawn artifacts set in the manuscript's .tex."""
    tables = [a.directory for a in paper.drawn() if not a.is_figure]
    assert tables == list(TABLES)
    for directory in TABLES:
        assert callable(getattr(paper.load(directory), "markdown", None)), directory


@pytest.mark.parametrize("directory, n", [("si/tab_agi_entropy", 2), ("si/tab_lps_ref", 1)])
def test_committed_the_entropy_tables_carry_their_unit_in_each_title(directory, n):
    """The unit once per table, in its title, as mathematics that no letter is glued to."""
    md = paper.load(directory).markdown()
    unit = r" $\mathrm{J\,mol_{atom}^{-1}\,K^{-1}}$"
    titles = [ln for ln in md.splitlines() if ln.startswith("**")]
    assert len(titles) == n and all(unit in t for t in titles), titles
    assert md.count(unit) == n


@pytest.mark.parametrize("cell, md", [
    (r"\makebox[2.1cm]{$h_\alpha$}", r"$h_\alpha$"),
    (r"\makebox[2.1cm]{Path $\alpha\to\beta$}", r"Path $\alpha\to\beta$"),
    (r"\emph{GNN encoder}", "*GNN encoder*"),
    (r"\quad Runs of 1~ns", "Runs of 1 ns"),
    ("380~K, 1~fs", "380 K, 1 fs"),
    (r"\quad Product basin $|\mathbf{b}-\mathbf{a}|$",
     r"Product basin $\lvert\mathbf{b}-\mathbf{a}\rvert$"),
    ("$|x|$", r"$\lvert{}x\rvert$"),
    ("$|x$", r"$\vert{}x$"),
    ("a | b", r"a \| b"),
    (r"$7.4\pm0.5$", r"$7.4\pm0.5$"),
    ("$a~b$", "$a~b$"),
    ("--", "–"),
    ("2--3", "2--3"),
])
def test_committed_text_rewrites_only_what_markdown_cannot_carry(cell, md):
    assert markdown_table.text(cell) == md


def test_committed_a_row_wider_than_the_header_is_refused():
    with pytest.raises(ValueError, match="3 cells under 2 columns"):
        markdown_table.table(["a", "b"], [["1", "2", "3"]])
