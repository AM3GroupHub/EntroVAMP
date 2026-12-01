"""figures/common/paper.py: the figure and table numbers, labels and files.

``paper.py`` numbers every figure and table as the manuscript did when it was read
(``paper.MANUSCRIPT_READ``). The manuscript parser below is held on a synthetic
manuscript; ``paper.py``'s own list is held consistent, and every number the documents
print beside a label is ``paper.py``'s.
"""
from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _paper():
    spec = importlib.util.spec_from_file_location(
        "figures_common_paper", REPO / "figures" / "common" / "paper.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod          # a dataclass looks its module up while it is built
    spec.loader.exec_module(mod)
    return mod


PAPER = _paper()


# ---------------------------------------------------------------------------
# the parser
# ---------------------------------------------------------------------------

_FLOAT = re.compile(r"\\begin\{(figure|table)\*?\}(.*?)\\end\{\1\*?\}", re.S)
_EVENT = re.compile(r"\\begin\{(?:figure|table)\*?\}|\\setcounter\{figure\}\{0\}"
                    r"|\\renewcommand\{\\thefigure\}\{S\\arabic\{figure\}\}")


def _uncomment(tex: str) -> str:
    """The text LaTeX reads: every ``%`` comment removed (an escaped ``\\%`` kept)."""
    return "\n".join(re.sub(r"(?<!\\)%.*", "", line) for line in tex.splitlines())


def _graphic(body: str) -> str | None:
    m = re.search(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", body)
    if not m:
        return None
    path = m.group(1).strip()
    path = path[len("figures/"):] if path.startswith("figures/") else path
    return path if Path(path).suffix else path + ".pdf"


def floats(tex: str, *, supplement: bool, tex_name: str) -> list[tuple[str, str, str]]:
    """(name, label, file) of every live figure and table of one .tex, in its order.

    Numbering as LaTeX does it here: figures and tables counted separately, in the
    order of their environments; in the main text a ``\\setcounter{figure}{0}`` starts
    the Extended Data figures; in the supplement every number carries an S. A table's
    file is the .tex it is set in.
    """
    text = _uncomment(tex)
    counts = {"figure": 0, "table": 0}
    extended = False
    out = []
    for m in _EVENT.finditer(text):
        if m.group(0).startswith("\\setcounter"):
            counts["figure"], extended = 0, True
            continue
        if m.group(0).startswith("\\renewcommand"):
            continue
        fl = _FLOAT.match(text, m.start())
        assert fl, f"an unclosed float at offset {m.start()}"
        kind, body = fl.group(1), fl.group(2)
        labels = re.findall(r"\\label\{([^}]*)\}", body)
        assert len(labels) == 1, f"a {kind} with labels {labels}"
        counts[kind] += 1
        n = counts[kind]
        if kind == "table":
            name, file = (f"Table S{n}" if supplement else f"Table {n}"), tex_name
        else:
            file = _graphic(body)
            if supplement:
                name = f"Fig. S{n}"
            else:
                name = f"Extended Data Fig. {n}" if extended else f"Fig. {n}"
        out.append((name, labels[0], file))
    return out


def manuscript_floats(main: str, si: str) -> list[tuple[str, str, str]]:
    return (floats(main, supplement=False, tex_name="main.tex")
            + floats(si, supplement=True, tex_name="Supplemental_Material.tex"))


def status(label: str, main: str, si: str) -> str:
    """"live": a float of the text LaTeX reads carries the label; "commented out": a
    ``\\label{}`` of it survives only inside a comment; "removed": no ``\\label{}`` of it is
    left, even where a comment still mentions the label (a ``\\ref`` in a commented caption
    is not a float)."""
    live = {lab for _, lab, _ in manuscript_floats(main, si)}
    if label in live:
        return "live"
    return "commented out" if f"\\label{{{label}}}" in main + si else "removed"


# ---------------------------------------------------------------------------
# bare clone: the parser on a synthetic manuscript
# ---------------------------------------------------------------------------

_MAIN = r"""
\begin{document}
\begin{figure*}[t]\includegraphics{figures/A.pdf}\caption{a}\label{fig:a}\end{figure*}
% \begin{table}[t]\caption{gone}\label{tab:gone}\end{table}
\begin{figure}[t]\includegraphics[width=1in]{figures/B.pdf}\caption{b}\label{fig:b}\end{figure}
\setcounter{figure}{0}
\renewcommand{\figurename}{Extended Data Fig.}
\begin{figure*}[t]\includegraphics{figures/ED.pdf}\caption{e}\label{edfig:e}\end{figure*}
\end{document}
"""
_SI = r"""
\renewcommand{\thefigure}{S\arabic{figure}}
\begin{table}\caption{t}\label{tab:t}\end{table}
\begin{figure*}\includegraphics{X/new.pdf}\caption{n}\label{fig:new}\end{figure*}
\begin{figure*}\includegraphics{figures/SI/SI_old}\caption{o}\label{fig:old}\end{figure*}
\begin{table}\caption{u 5\% off}\label{tab:u}\end{table}
"""


def test_committed_the_parser_numbers_main_text_extended_data_and_si():
    assert manuscript_floats(_MAIN, _SI) == [
        ("Fig. 1", "fig:a", "A.pdf"), ("Fig. 2", "fig:b", "B.pdf"),
        ("Extended Data Fig. 1", "edfig:e", "ED.pdf"),
        ("Table S1", "tab:t", "Supplemental_Material.tex"),
        ("Fig. S1", "fig:new", "X/new.pdf"), ("Fig. S2", "fig:old", "SI/SI_old.pdf"),
        ("Table S2", "tab:u", "Supplemental_Material.tex")]


def test_committed_a_figure_inserted_first_shifts_every_number_and_is_caught():
    """The case that made this test: a new first SI figure renumbers every later one."""
    before = floats(_SI.replace(
        r"\begin{figure*}\includegraphics{X/new.pdf}\caption{n}\label{fig:new}\end{figure*}",
        ""), supplement=True, tex_name="Supplemental_Material.tex")
    after = floats(_SI, supplement=True, tex_name="Supplemental_Material.tex")
    assert ("Fig. S1", "fig:old", "SI/SI_old.pdf") in before
    assert ("Fig. S2", "fig:old", "SI/SI_old.pdf") in after
    assert before != [f for f in after if f[1] != "fig:new"]


def test_committed_a_commented_float_and_a_commented_mention_are_not_floats():
    """A float inside a comment is "commented out"; a label that only a comment still
    mentions (its float deleted, a ``\\ref`` left in a commented caption) is "removed"."""
    si = _SI + "% Fig.~\\ref{fig:dropped} showed the old run.\n"
    assert status("fig:a", _MAIN, si) == "live"
    assert status("tab:gone", _MAIN, si) == "commented out"
    assert status("fig:dropped", _MAIN, si) == "removed"
    assert "fig:dropped" in si and "tab:gone" in _MAIN


def test_committed_paper_py_names_the_manuscript_commit_it_was_read_at():
    commit, date = PAPER.MANUSCRIPT_READ
    assert re.fullmatch(r"[0-9a-f]{7,40}", commit)
    assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", date)


def test_committed_paper_py_numbers_its_own_list_consistently():
    """Without the manuscript: paper.py's own SI figures and tables are S1, S2, ... in
    its order, and its main-text figures 1, 2, ..., so a hand renumbering that skips or
    repeats a number fails on a bare clone."""
    seen: dict[str, list[int]] = {}
    for a in PAPER.ARTIFACTS:
        m = re.fullmatch(r"(Fig\. S|Table S|Fig\. |Extended Data Fig\. )(\d+)", a.name)
        if m:
            seen.setdefault(m.group(1), []).append(int(m.group(2)))
    for prefix, numbers in seen.items():
        assert numbers == list(range(1, len(numbers) + 1)), (prefix, numbers)


# ---------------------------------------------------------------------------
# with the manuscript
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# bare clone: a number printed beside its label in the documents is paper.py's
# ---------------------------------------------------------------------------

_NAMED = re.compile(r"((?:Extended Data )?(?:Fig\.|Table) S?\d+) \(`([a-z]+:[A-Za-z_]+)`\)")


def misnamed(texts: dict[str, str]) -> list[str]:
    """Every "<number> (`<label>`)" of the texts whose label paper.py lists with another
    number (a label the paper no longer has, named as history, is not checked here)."""
    names = {a.label: a.name for a in PAPER.ARTIFACTS}
    return [f"{doc}: {m.group(0)} (paper.py: {names[m.group(2)]})"
            for doc, text in texts.items() for m in _NAMED.finditer(" ".join(text.split()))
            if m.group(2) in names and names[m.group(2)] != m.group(1)]


def _markdown() -> dict[str, str]:
    import subprocess
    files = subprocess.run(["git", "ls-files", "-z", "--", "*.md"], cwd=REPO,
                           capture_output=True, text=True).stdout.split("\0")
    return {f: (REPO / f).read_text() for f in files if f and (REPO / f).is_file()}


def test_committed_every_number_printed_beside_a_label_is_paper_pys():
    """A document that names an artifact by number and label, "Table S8 (`tab:agi_entropy`)",
    prints paper.py's number: a renumbering that misses it fails on a bare clone."""
    texts = _markdown()
    if not texts:
        pytest.skip("not a git checkout")
    assert any(_NAMED.search(t) for t in texts.values()), "no number beside a label found"
    assert not misnamed(texts), "\n".join(misnamed(texts))
    assert misnamed({"x.md": "Table S9 (`tab:agi_entropy`)"}), "a stale number went unnoticed"


#: Labels of earlier versions of the paper that the documents name on purpose, as earlier
#: ones: label -> (what it was, the Markdown files allowed to name it).
EARLIER_LABELS: dict[str, tuple[str, tuple[str, ...]]] = {}

_BARE = re.compile(r"`((?:ed)?(?:fig|tab):[A-Za-z0-9_]+)`")


def stale_labels(texts: dict[str, str]) -> list[str]:
    """Every backticked `fig:` / `tab:` / `edfig:` label of the texts that paper.py does not
    list, unless EARLIER_LABELS allows that file to name it."""
    known = {a.label for a in PAPER.ARTIFACTS}
    return [f"{doc}: `{m.group(1)}`" for doc, text in texts.items()
            for m in _BARE.finditer(text) if m.group(1) not in known
            and doc not in EARLIER_LABELS.get(m.group(1), ("", ()))[1]]


def test_committed_every_bare_label_is_paper_pys_or_a_named_earlier_one():
    """A document that names an artifact by its label alone, `tab:es`, names one paper.py
    lists: a label the paper dropped, left in a sentence, fails on a bare clone."""
    texts = _markdown()
    if not texts:
        pytest.skip("not a git checkout")
    assert not stale_labels(texts), "\n".join(stale_labels(texts))
    for label, (_, files) in EARLIER_LABELS.items():
        assert label not in {a.label for a in PAPER.ARTIFACTS}, label
        assert all(f"`{label}`" in texts.get(f, "") for f in files), label
    # MUTATION: a dropped label, and an earlier label outside its allowed files, are caught
    assert stale_labels({"x.md": "the figure `fig:si_dropped`"})
    assert stale_labels({"README.md": "the former `tab:entropy`"})
    assert not stale_labels({"x.md": "Table S6 (`tab:es`) and `edfig:agi_es_latent`"})
