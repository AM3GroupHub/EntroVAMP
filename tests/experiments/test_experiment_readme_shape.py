"""The six experiment READMEs share one short shape (docs/testing.md: bare).

Each is an orientation page: a title, one opening paragraph of at most 50 words, then
``## Reproduce`` (at most 35 lines), ``## Steps`` and ``## Documentation``, in this order and
no other second-level heading (plain third-level subsections are allowed), at most 60 lines
and its own word cap in all, no forbidden heading (the list of tests/md/test_md_folder.py),
no other paragraph or list item over 70 words, no prose line over 100 characters and no
table cell over 100 characters of source. The detail lives in each experiment's page under
docs/experiments/. Bare clone: it reads committed files only.
"""
from __future__ import annotations

import re
from pathlib import Path

import pytest

from test_md_folder import FORBIDDEN_HEADINGS, is_forbidden

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = ("quickstart", "entropy_agi", "entropy_lps", "es_agi")
MAX_LINES = 60
MAX_REPRODUCE_LINES = 35
MAX_CELL = 100
MAX_LINE = 100
MAX_OPENING_WORDS = 50
MAX_BLOCK_WORDS = 70
#: each README's word cap: its word count when it was made short, rounded up to the next 50
#: (the rule of every cap, here and in tests/repo/test_readme_shape.py)
WORD_CAP = {"quickstart": 300, "entropy_agi": 350,
            "entropy_lps": 350, "es_agi": 400}
SECTIONS = ["Reproduce", "Steps", "Documentation"]


def _headings(text: str) -> list[tuple[int, int, str]]:
    """(line index, level, title) of every Markdown heading outside fenced blocks."""
    out, fenced = [], False
    for i, line in enumerate(text.splitlines()):
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        m = None if fenced else re.match(r"^(#+) (.*)$", line)
        if m:
            out.append((i, len(m.group(1)), m.group(2).strip()))
    return out


def _cells(text: str) -> list[str]:
    """Every cell of every table row (a line starting with '|'), outside fenced blocks;
    an escaped pipe stays inside its cell."""
    cells, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if fenced or not line.startswith("|"):
            continue
        cells += [c.strip() for c in re.split(r"(?<!\\)\|", line.strip())[1:-1]]
    return cells


def _prose_blocks(text: str) -> list[tuple[str, str]]:
    """(kind, text) of every paragraph and list item outside fenced blocks, tables and
    headings; kind is "opening" for the text between the title and the first section."""
    blocks, cur, fenced, opening = [], [], False, True

    def flush():
        if cur:
            blocks.append(("opening" if opening else "block", " ".join(cur)))
            cur.clear()

    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            flush()
            fenced = not fenced
            continue
        if fenced:
            continue
        if line.startswith("#"):
            flush()
            if line.startswith("## "):
                opening = False
            continue
        if not line.strip() or line.startswith("|"):
            flush()
            continue
        if re.match(r"^\s*(?:[-*]|\d+\.) ", line):    # a list item starts a new block
            flush()
        cur.append(line.strip())
    flush()
    return blocks


def _prose_lines(text: str) -> list[str]:
    """Every line outside fenced blocks and tables."""
    out, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        if not fenced and not line.startswith("|"):
            out.append(line)
    return out


def problems(text: str, word_cap: int | None = None) -> list[str]:
    """What keeps a README from the shape; [] when it has it."""
    bad = []
    lines = text.splitlines()
    if len(lines) > MAX_LINES:
        bad.append(f"{len(lines)} lines, more than {MAX_LINES}")
    heads = _headings(text)
    if not heads or heads[0][:2] != (0, 1):
        bad.append("the first line is not the one title")
    if sum(level == 1 for _, level, _ in heads) != 1:
        bad.append("more than one title")
    second = [(i, title) for i, level, title in heads if level == 2]
    if [title for _, title in second] != SECTIONS:
        bad.append(f"second-level headings {[t for _, t in second]}, not {SECTIONS}")
    else:
        start, stop = second[0][0], second[1][0]
        if stop - start > MAX_REPRODUCE_LINES:
            bad.append(f"Reproduce is {stop - start} lines, more than {MAX_REPRODUCE_LINES}")
    for _, level, title in heads:
        if level > 3:
            bad.append(f"a heading deeper than a subsection: {title}")
        if is_forbidden(title):
            bad.append(f"a forbidden heading: {title}")
    bad += [f"a table cell of {len(c)} characters: {c[:60]}..." for c in _cells(text)
            if len(c) > MAX_CELL]
    bad += [f"a prose line of {len(ln)} characters: {ln[:60]}..." for ln in _prose_lines(text)
            if len(ln) > MAX_LINE]
    blocks = _prose_blocks(text)
    opening = [b for kind, b in blocks if kind == "opening"]
    if len(opening) != 1:
        bad.append(f"{len(opening)} opening paragraphs, not one")
    elif len(opening[0].split()) > MAX_OPENING_WORDS:
        bad.append(f"an opening paragraph of {len(opening[0].split())} words")
    bad += [f"a paragraph or list item of {len(b.split())} words: {b[:60]}..."
            for kind, b in blocks if kind == "block" and len(b.split()) > MAX_BLOCK_WORDS]
    if word_cap is not None and len(text.split()) > word_cap:
        bad.append(f"{len(text.split())} words, more than {word_cap}")
    return bad


@pytest.mark.parametrize("exp", EXPERIMENTS)
def test_the_experiment_readme_has_the_short_shape(exp):
    text = (REPO / "experiments" / exp / "README.md").read_text()
    bad = problems(text, WORD_CAP[exp])
    assert bad == [], f"experiments/{exp}/README.md: " + "; ".join(bad)
    assert (REPO / "docs" / "experiments" / f"{exp}.md").is_file(), exp
    assert f"docs/experiments/{exp}.md" in text, "the README links its experiment's page"


def _words(n: int) -> str:
    """n words, ten to a line, so that only the word count breaks a rule."""
    return "\n".join(" ".join(["word"] * len(range(i, min(i + 10, n))))
                     for i in range(0, n, 10))


def test_the_shape_check_catches_each_kind_of_drift():
    """MUTATION: each rule, broken alone on a README that passes, fails."""
    good = ("# x\n\nOne paragraph.\n\n## Reproduce\n\n```bash\n# a comment\n```\n\n"
            "## Steps\n\n| step | does |\n| --- | --- |\n| `a` | b \\| c |\n\n"
            "### Retraining\n\nText.\n\n## Documentation\n\n- a link\n")
    assert problems(good) == []
    assert problems(good + "\n" * MAX_LINES)
    assert problems(good.replace("## Steps", "## The steps"))
    assert problems(good.replace("## Documentation", "## Where the detail is"))
    assert problems(good.replace("### Retraining", "### What is not here yet"))
    assert problems(good.replace("### Retraining", "## Known oddities"))
    assert problems(good.replace("| b \\| c |", "| " + "b" * (MAX_CELL + 1) + " |"))
    assert problems(good.replace("```bash\n", "```bash\n" + "x\n" * MAX_REPRODUCE_LINES))
    assert problems(good.replace("## Reproduce", "## Steps", 1))
    assert problems("\n" + good)
    assert problems(good, word_cap=len(good.split()) - 1)
    assert problems(good.replace("One paragraph.", _words(MAX_OPENING_WORDS + 1)))
    assert problems(good.replace("One paragraph.", "One paragraph.\n\nAnother."))
    assert problems(good.replace("Text.", _words(MAX_BLOCK_WORDS + 1)))
    assert problems(good.replace("- a link", "- " + _words(MAX_BLOCK_WORDS + 1)))
    assert problems(good.replace("Text.", "x" * (MAX_LINE + 1)))
    assert not problems(good.replace("Text.", _words(MAX_BLOCK_WORDS)))
    assert not problems(good.replace("One paragraph.", _words(MAX_OPENING_WORDS)))
    assert not problems(good.replace("# a comment", "# " + "x" * (MAX_LINE + 1)))
    assert not problems(good.replace("# a comment", "# what you get"))
    tilde = good.replace("```bash\n# a comment\n```", "~~~\n# what you get\n~~~")
    assert "~~~" in tilde and not problems(tilde)
