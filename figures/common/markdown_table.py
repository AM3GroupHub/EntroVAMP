"""A paper table as GitHub-flavoured Markdown, built from the cell strings its LaTeX body prints.

Each table's ``draw.py`` forms its cells once and hands the same strings to its LaTeX body
and to ``table`` here, so the two cannot differ. ``text`` rewrites only what Markdown
cannot carry as it is: LaTeX text-mode markup outside ``$...$``, the ``--`` that LaTeX
prints as an en dash, and a ``|``, which would end a table cell (``\\lvert``/``\\rvert``
inside mathematics, where an escaped pipe would reach the renderer of some viewers as a
double bar, and ``\\|`` outside it).
"""
from __future__ import annotations

import re

#: a cell LaTeX prints as an en dash, as it is shown in Markdown
EN_DASH = ("--", "\u2013")
#: a box around a cell, which may hold mathematics: unwrapped first
_BOX = re.compile(r"\\makebox\[[^\]]*\]\{([^{}]*)\}")
#: text-mode markup outside $...$ -> its Markdown, in this order
_TEXT = (
    (re.compile(r"\\emph\{([^{}]*)\}"), r"*\1*"),
    (re.compile(r"\\quad\s*"), ""),
    (re.compile(r"~"), " "),
    (re.compile(r"\|"), r"\\|"),
)


def _bars(math: str) -> str:
    """The pipes of one ``$...$`` as ``\\lvert`` and ``\\rvert``, in pairs (``\\vert`` if odd)."""
    n = math.count("|")
    out, k = [], 0
    for i, ch in enumerate(math):
        if ch != "|":
            out.append(ch)
            continue
        word = r"\vert" if n % 2 else (r"\lvert" if k % 2 == 0 else r"\rvert")
        k += 1
        nxt = math[i + 1:i + 2]
        out.append(word + ("{}" if nxt.isalpha() else ""))
    return "".join(out)


def text(cell: str) -> str:
    """One LaTeX cell as a Markdown table cell: a whole cell ``--`` -> an en dash,
    ``\\makebox[w]{x}`` -> x, ``\\emph{x}`` -> ``*x*``, ``\\quad`` dropped, ``~`` -> a space,
    ``|`` -> ``\\|``; inside ``$...$`` only ``|`` -> ``\\lvert``/``\\rvert``."""
    if cell == EN_DASH[0]:
        return EN_DASH[1]
    parts = _BOX.sub(r"\1", cell).split("$")
    for i, part in enumerate(parts):
        if i % 2:                              # the odd parts are mathematics
            parts[i] = _bars(part)
        else:
            for pattern, repl in _TEXT:
                part = pattern.sub(repl, part)
            parts[i] = part
    return "$".join(parts)


def _row(cells) -> str:
    return "| " + " | ".join(cells) + " |"


def table(header, rows) -> str:
    """A GFM table: a ``header`` row and ``rows`` of LaTeX cells, each cell through ``text``;
    a short row is padded with empty cells."""
    header = [text(c) for c in header]
    lines = [_row(header), "|" + "|".join(["---"] * len(header)) + "|"]
    for cells in rows:
        cells = [text(c) for c in cells]
        if len(cells) > len(header):
            raise ValueError(f"a row of {len(cells)} cells under {len(header)} columns: {cells}")
        lines.append(_row(cells + [""] * (len(header) - len(cells))))
    return "\n".join(lines)
