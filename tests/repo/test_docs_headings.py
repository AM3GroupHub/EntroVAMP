"""Every page under docs/ has plain headings.

A heading of a tracked ``docs/**/*.md`` page (outside fenced code, where a ``#`` line is a
comment) may not hold a phrase of ``FORBIDDEN_HEADINGS`` (tests/md/test_md_folder.py,
matched without case and as whole words): an invented, narrative or teasing title rather
than one that says what the section holds. The list carries the titles docs/ used to have, so that they
cannot come back.

Bare mode: it needs only the checkout and ``git``.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from test_md_folder import _QUESTION_WORD, is_forbidden

REPO = Path(__file__).resolve().parents[2]


def headings(text: str) -> list[str]:
    """The heading lines of a Markdown text, outside fenced code (``` or ~~~)."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not fenced and re.match(r"^#{1,6} ", line):
            out.append(line)
    return out


def forbidden(texts: dict[str, str]) -> list[str]:
    return [f"{path}: {h}" for path, text in texts.items() for h in headings(text)
            if is_forbidden(h)]


def _pages() -> dict[str, str]:
    files = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", "docs"],
                           capture_output=True, text=True, check=True).stdout.split()
    return {f: (REPO / f).read_text() for f in files if f.endswith(".md")}


def test_committed_every_docs_heading_is_plain():
    pages = _pages()
    assert "docs/contract.md" in pages and "docs/experiments/es_agi.md" in pages
    assert forbidden(pages) == [], "\n".join(forbidden(pages))


def test_committed_a_forbidden_heading_is_caught_and_a_comment_is_not():
    """MUTATION: each removed title, put back as a heading of a page, fails; the same words
    in a code block's comment, or in a sentence, do not."""
    for title in ("## The two traps", "## What was not exercised",
                  "## What this release ran, and what it did not",
                  "### The research record's per-seed sentence is wrong",
                  "### What actually bit", "## Conventions that had to be found",
                  "## Low-occupancy states at the published K: rare, real, and kept",
                  "## Run folders and trajectory caches are not here",
                  "## What is in the repository, and what is not",
                  "## Two things to know before reading the numbers", "#### Known oddities"):
        assert forbidden({"docs/x.md": f"# X\n\n{title}\n"}), title
    assert not forbidden({"docs/x.md": "# X\n\n```bash\n# the two traps\n```\n"})
    assert not forbidden({"docs/x.md": "# X\n\nThe two traps are below.\n## Wall times\n"})
    for question in ("## What each figdata holds", "## How close each drawing comes",
                     "## Are the states usable?"):
        assert forbidden({"docs/x.md": f"# X\n\n{question}\n"}), question
    assert not forbidden({"docs/x.md": "# X\n\n~~~\n## What actually bit\n~~~\n"})
    assert forbidden({"docs/x.md": "# X\n\n~~~\nx\n~~~\n## What actually bit\n"})


def test_committed_plain_headings_with_a_listed_word_inside_pass():
    """Whole-word matching: plain titles that hold a listed word inside a longer one, or
    in another phrase, are not caught."""
    for honest in ("## Bootstraps and error bars", "## Wrong numbers", "## Noted values"):
        assert not forbidden({"docs/x.md": f"# X\n\n{honest}\n"}), honest


_SEPARATOR = re.compile(r"^\s*\|[\s:|-]*-[\s:|-]*\|\s*$")


def wh_header_cells(text: str) -> list[str]:
    """The header cells of a text's Markdown tables (the row above a ``| --- |`` line,
    outside fenced code) that start with What, How, Why, Which, Where or When."""
    out, fenced, lines = [], False, text.splitlines()
    for i, line in enumerate(lines):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if (fenced or not line.lstrip().startswith("|") or i + 1 >= len(lines)
                or not _SEPARATOR.match(lines[i + 1])):
            continue
        out += [c.strip() for c in line.strip().strip("|").split("|")
                if _QUESTION_WORD.match(c.strip().strip("*`"))]
    return out


def test_committed_no_table_header_starts_with_a_question_word():
    files = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", "*.md"],
                           capture_output=True, text=True, check=True).stdout.split()
    bad = [f"{f}: {c}" for f in files for c in wh_header_cells((REPO / f).read_text())]
    assert bad == [], "\n".join(bad)


def test_committed_a_question_word_header_cell_is_caught():
    """MUTATION: a header cell starting with a question word fails; the same word in a
    body row, or in a code block, does not."""
    assert wh_header_cells("| file | what it is |\n| --- | --- |\n| a | b |\n") == ["what it is"]
    assert wh_header_cells("| piece | Where it comes from |\n|:--|--:|\n") == ["Where it comes from"]
    assert wh_header_cells("| file | contents |\n| --- | --- |\n| a | what it is |\n") == []
    assert wh_header_cells("```\n| what | x |\n| --- | --- |\n```\n") == []
