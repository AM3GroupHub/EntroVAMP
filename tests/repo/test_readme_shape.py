"""Every README is short and has plain headings.

Each tracked ``README.md`` has a line cap and a word cap, stated in ``CAPS`` below, and
no paragraph or list item of more than ``MAX_PARAGRAPH_WORDS`` words (``PARAGRAPH_CAP``
words in the READMEs it names: the system READMEs of md/ and the top README). A word cap is the
README's word count when it was made short, rounded up to the next 50 (the rule of every
cap here and in tests/experiments/test_experiment_readme_shape.py). Exempt from the caps
here are the six experiment READMEs (``experiments/<exp>/README.md``), which that file caps;
a test below holds that it exists and covers exactly those six, so the exemption cannot
outlive it. A README outside both sets fails until it is given caps here. No tracked
README has a heading of the headings ruled out (``FORBIDDEN_HEADINGS`` of
tests/md/test_md_folder.py, matched without case and as whole words).

Words are counted outside code blocks and HTML tags (so outside the banner's alt text),
with a link counted by its text, not its target. A paragraph is a block of prose lines
between blank lines; a table, a code block, an HTML line and a heading are not
paragraphs, and each list item is one.

Bare mode: it needs only the checkout and ``git``.
"""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

from test_md_folder import FORBIDDEN_HEADINGS, heading_lines, is_forbidden

REPO = Path(__file__).resolve().parents[2]

#: path -> (the most lines, the most words) it may have: the lines rounded up to the next
#: ten, the words to the next 50 (the system READMEs of md/: 55 lines and 350 words, under
#: the 60 lines of tests/md/test_md_folder.py)
CAPS = {
    "README.md": (110, 450),     # 100 lines, room for the arXiv fields of its BibTeX
    "experiments/README.md": (50, 300),
    "checkpoints/README.md": (50, 300),
    "figures/README.md": (50, 300),
    "data/README.md": (50, 350),
    "data/tiny/README.md": (50, 250),
    "data/tiny/es_agi_demo_run/README.md": (40, 250),
    "md/README.md": (50, 300),
    "md/agi/README.md": (55, 350),
    "md/es/agi/README.md": (55, 350),
    "md/li3ps4/README.md": (55, 350),
}
MAX_PARAGRAPH_WORDS = 70
#: path -> a smaller paragraph cap than MAX_PARAGRAPH_WORDS (the top README: 50 too)
PARAGRAPH_CAP = {f"md/{s}/README.md": 50 for s in ("agi", "li3ps4", "es/agi")}
PARAGRAPH_CAP["README.md"] = 50


def paragraph_cap(path: str) -> int:
    return PARAGRAPH_CAP.get(path, MAX_PARAGRAPH_WORDS)


#: path -> (the longest prose line, the longest table row) in characters of source, outside
#: code blocks: lines that fit a GitHub page without wrapping
LINE_CAP = {f"md/{s}/README.md": (100, 110) for s in ("agi", "li3ps4", "es/agi")}


def long_lines(path: str, text: str) -> list[str]:
    """The prose lines and table rows of a README in LINE_CAP that are over its caps."""
    if path not in LINE_CAP:
        return []
    prose_cap, row_cap = LINE_CAP[path]
    bad, fenced = [], False
    for line in text.splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            fenced = not fenced
            continue
        cap = row_cap if line.startswith("|") else prose_cap
        if not fenced and len(line) > cap:
            bad.append(f"{path}: a line of {len(line)} characters, over {cap}: {line[:50]!r}")
    return bad
#: the six experiment READMEs, capped by tests/experiments/test_experiment_readme_shape.py
EXPERIMENT_README = re.compile(r"^experiments/[a-z_]+/README\.md$")

_FENCE = re.compile(r"^(```|~~~).*?^\1[^\n]*$", re.M | re.S)
_TAG = re.compile(r"<[^>]*>", re.S)
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_ITEM = re.compile(r"^\s*(?:[-*]|\d+\.)\s")


def _prose(text: str) -> str:
    """The text with code blocks and HTML tags removed and links read as their text."""
    return _LINK.sub(r"\1", _TAG.sub(" ", _FENCE.sub("", text)))


def words(text: str) -> int:
    """The words of a README: tokens with a letter or a digit, outside code and tags."""
    return sum(1 for t in _prose(text).split() if re.search(r"\w", t))


def paragraphs(text: str) -> list[str]:
    """Every paragraph and every list item of the prose, as one string each."""
    out, block = [], []

    def flush():
        if block:
            out.append(" ".join(block))
            block.clear()

    for line in _prose(text).splitlines():
        s = line.strip()
        if not s or s.startswith(("#", "|")) or set(s) <= set("-*_ "):
            flush()
            continue
        if _ITEM.match(line):
            flush()
        block.append(s)
    flush()
    return out


def _tracked_readmes() -> list[str]:
    out = subprocess.run(["git", "-C", str(REPO), "ls-files", "--", "README.md", "*/README.md"],
                         capture_output=True, text=True, check=True).stdout.split()
    return sorted(p for p in out if p == "README.md" or p.endswith("/README.md"))


def shape_problems(texts: dict[str, str]) -> list[str]:
    """Every README of ``texts`` (path -> text) over a cap, without caps, with a paragraph
    over its paragraph cap, or with a forbidden heading. [] when all hold."""
    bad = []
    for path, text in texts.items():
        lines = text.splitlines()
        if EXPERIMENT_README.match(path):
            pass
        elif path not in CAPS:
            bad.append(f"{path}: no caps; give it a line and a word cap in "
                       "tests/repo/test_readme_shape.py")
        else:
            max_lines, max_words = CAPS[path]
            if len(lines) > max_lines:
                bad.append(f"{path}: {len(lines)} lines, over its cap of {max_lines}")
            if words(text) > max_words:
                bad.append(f"{path}: {words(text)} words, over its cap of {max_words}")
            bad += [f"{path}: a paragraph of {len(p.split())} words: {p[:60]!r}..."
                    for p in paragraphs(text) if len(p.split()) > paragraph_cap(path)]
            bad += long_lines(path, text)
        bad += [f"{path}: forbidden heading {line!r}" for line in heading_lines(text)
                if is_forbidden(line)]
    return bad


def _texts() -> dict[str, str]:
    return {p: (REPO / p).read_text() for p in _tracked_readmes()}


def test_committed_every_readme_is_within_its_caps_with_plain_headings():
    texts = _texts()
    assert "README.md" in texts and "experiments/README.md" in texts
    assert not shape_problems(texts), "\n".join(shape_problems(texts))


def test_committed_the_exempt_experiment_readmes_are_the_companion_guards():
    """The exemption above stands only while tests/experiments/test_experiment_readme_shape.py
    caps exactly the experiment READMEs it exempts, with the same forbidden headings."""
    import test_experiment_readme_shape as companion
    assert (REPO / "tests" / "experiments" / "test_experiment_readme_shape.py").is_file()
    exempt = {p for p in _tracked_readmes() if EXPERIMENT_README.match(p)}
    covered = {f"experiments/{e}/README.md" for e in companion.EXPERIMENTS}
    assert exempt == covered, sorted(exempt ^ covered)
    assert set(companion.WORD_CAP) == set(companion.EXPERIMENTS)
    assert companion.FORBIDDEN_HEADINGS is FORBIDDEN_HEADINGS     # one list for both


def test_committed_every_capped_readme_exists():
    """Caps for a README that is gone are stale: the table follows the tree."""
    tracked = set(_tracked_readmes())
    assert not [p for p in CAPS if p not in tracked]


def test_committed_the_counts_read_prose_only():
    text = ("# T\n\n<p><img alt=\"one two three four\" src=\"x.png\"></p>\n\n"
            "Five words [in a link](docs/a-long-target.md) here.\n\n"
            "```bash\nnot counted at all\n```\n\n| a | b |\n|---|---|\n\n"
            "- item one\n  continued\n- item two\n")
    assert words(text) == 1 + 6 + 2 + 3 + 2           # T, the sentence, a b, the two items
    assert paragraphs(text) == ["Five words in a link here.", "- item one continued",
                                "- item two"]


def test_committed_a_long_readme_a_long_paragraph_and_a_forbidden_heading_are_caught():
    """MUTATION: one line over a line cap, one word over a word cap, a paragraph or a list
    item one word over the paragraph limit, a new README with no caps, and a forbidden
    heading (in a capped README and in an experiment README) each fail."""
    texts = _texts()
    for path, (max_lines, max_words) in CAPS.items():
        assert shape_problems({path: "- x\n" * (max_lines + 1)}), path
        assert not shape_problems({path: "- x\n" * max_lines}), path
        def items(n):                       # n words in list items of at most 40
            return "".join("- " + "w " * min(40, n - k) + "\n" for k in range(0, n, 40))
        assert not shape_problems({path: items(max_words)}), path
        assert shape_problems({path: items(max_words + 1)}), path
    for path in CAPS:                       # every capped README, none exempt
        long = "w " * (paragraph_cap(path) + 1)
        for body in (long + "\n", "- " + long + "\n", "Lead line\n" + long + "\n"):
            assert shape_problems({path: "# x\n\n" + body}), (path, body[:20])
        assert not shape_problems({path: "# x\n\n" + "w " * paragraph_cap(path) + "\n"}), path
    assert set(PARAGRAPH_CAP) <= set(CAPS)
    assert shape_problems({"docs/new/README.md": "# new\n"})
    for heading in ("## What is not here yet", "## The results contract",
                    "### What is NOT recorded", "## Two things to know first"):
        assert shape_problems({"README.md": f"# EntroVAMP\n{heading}\n"}), heading
        assert shape_problems({"experiments/es_agi/README.md": f"# es_agi\n{heading}\n"})
    assert not shape_problems({"README.md": "# x\n## Usage\n## Licence\n## Documentation\n"})
    for honest in ("## Bootstraps and error bars", "## Wrong numbers", "## Noted values"):
        assert not shape_problems({"README.md": f"# x\n{honest}\n"}), honest
    for question in ("## Where the detail is", "## Why it matters", "## Is it converged?"):
        assert shape_problems({"data/README.md": f"# x\n{question}\n"}), question
    for fence in ("```", "~~~"):            # a comment in a code block is no heading
        assert not shape_problems({"README.md": f"# x\n{fence}sh\n# what you get\n{fence}\n"})
    for path, (prose_cap, row_cap) in LINE_CAP.items():      # line caps of the md READMEs
        assert shape_problems({path: "# x\n\n" + "w" * (prose_cap + 1) + "\n"}), path
        assert not shape_problems({path: "# x\n\n" + "w" * prose_cap + "\n"}), path
        assert shape_problems({path: "# x\n\n|" + "w" * row_cap + "\n"}), path
        assert not shape_problems({path: "# x\n\n|" + "w" * (row_cap - 1) + "\n"}), path
        assert not shape_problems({path: "# x\n\n```\n" + "w" * 200 + "\n```\n"}), path
    assert set(LINE_CAP) <= set(CAPS)
    assert not shape_problems(texts)


# The top README's first screen: the title is exactly "EntroVAMP", the "under construction"
# note is gone, the one image is the framework figure, and every heading is a short noun
# phrase (none opens with a question word or ends with a question mark).

TOP_IMAGE = "figures/readme/framework.png"
_H1 = re.compile(r"<h1[^>]*>(.*?)</h1>", re.S)
_IMG = re.compile(r"<img\b[^>]*\bsrc=\"([^\"]+)\"|!\[[^\]]*\]\(([^)\s]+)")
_QUESTION_WORDS = ("what", "how", "why", "which", "where", "when")


def top_readme_problems(text: str) -> list[str]:
    """What the top README's text breaks of the rules above. [] when all hold."""
    bad = []
    h1 = _H1.findall(text)
    if [h.strip() for h in h1] != ["EntroVAMP"] or not text.startswith("<h1"):
        bad.append(f"the README opens with one <h1> that is exactly 'EntroVAMP', not {h1!r}")
    if re.search(r"under construction", text, re.I):
        bad.append("the 'under construction' note is back")
    images = [a or b for a, b in _IMG.findall(text)
              if "img.shields.io" not in (a or b)]
    if images != [TOP_IMAGE]:
        bad.append(f"the one image is {TOP_IMAGE}, not {images!r}")
    for line in text.splitlines():
        if line.startswith("#"):
            words_ = line.lstrip("#").strip().split()
            if not words_ or words_[0].lower() in _QUESTION_WORDS or line.rstrip().endswith("?"):
                bad.append(f"heading {line!r} is not a short noun phrase")
    return bad


def test_committed_the_top_readme_has_its_title_its_figure_and_plain_headings():
    text = (REPO / "README.md").read_text()
    assert not top_readme_problems(text), "\n".join(top_readme_problems(text))
    assert (REPO / TOP_IMAGE).is_file()


def test_committed_a_changed_title_the_note_a_second_image_or_a_question_heading_is_caught():
    """MUTATION: another title, a second <h1>, the note put back, a second image or none,
    and a heading that opens with a question word each fail."""
    text = (REPO / "README.md").read_text()
    head = '<h1 align="center">EntroVAMP</h1>'
    assert text.startswith(head)
    for bad in (text.replace(head, '<h1 align="center">EntroVAMP toolkit</h1>', 1),
                text.replace(head, "<h1>Entrovamp</h1>", 1),
                head + "\n" + text,
                "> [!NOTE]\n> **This code is under construction.**\n\n" + text,
                text + '\n<img src="figures/out/x.png">\n',
                text + "\n![x](figures/readme/other.png)\n",
                text.replace(TOP_IMAGE, "figures/readme/banner.png"),
                text + "\n## How it works\n",
                text + "\n## Where is the data?\n"):
        assert top_readme_problems(bad), bad[:80]
    assert not top_readme_problems(text + "\n## Method\n")
