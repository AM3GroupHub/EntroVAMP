# SPDX-License-Identifier: GPL-3.0-or-later
"""The repository's licences: GPL-3.0-or-later for the code and the released files,
CC BY 4.0 for the data, the figures drawn here and the documents made by this project.

Five places carry them, and each can drift on its own:

* ``LICENSE``: the GNU General Public License version 3, the FSF's text byte for byte
  (its SHA-256 below);
* ``LICENSES/CC-BY-4.0.txt``: the Creative Commons Attribution 4.0 International legal
  code, Creative Commons' plain text byte for byte (its SHA-256 below);
* ``pyproject.toml``: the package metadata (``license``, ``license-files``; no trove
  licence classifier, which setuptools refuses beside a licence expression; no
  ``setup.py`` or ``setup.cfg`` with a licence field of its own). The package is the
  code: CC BY 4.0 is not in its metadata;
* ``docs/licensing.md``: the notice that makes it "or later" (the licence text alone does
  not), the copyright line and the SPDX identifier; ``README.md``'s "Licence" section
  names both grants and points there;
* no tracked text file states another licence for this package or repository: every
  ``SPDX-License-Identifier:`` line names GPL-3.0-or-later, and every statement of the
  forms "this package / repository / code / EntroVAMP ... is licensed / released /
  distributed / available under X", "Licensed under X" at the start of a line, or
  "EntroVAMP is X-licensed" has the GNU General Public License as its X (a sentence that
  merely names the GPL beside another licence does not pass). The one other X accepted is
  CC BY 4.0, and only in the grant's own words, "the data, the figures drawn here and the
  documents made by this project are licensed under CC BY 4.0" (``CC_BY_GRANT``), with
  nothing after it in the sentence that extends it to the code: a CC BY statement for the
  code, the package or the repository fails. The scopes are checked too
  (``scope_licence_claims``): a statement that the released (model) files are under
  anything but the GPL, that data, figures or documents are under anything but CC BY 4.0
  or the GPL, "<subject> is <licence id>" with a licence the subject does not have, and
  any "public domain" claim. The files that carry a
  third-party notice are read too: they name other licences for the code they took,
  never for this package. A sentence about a dependency's licence ("lightning is
  distributed under Apache-2.0") is not such a statement and passes.

Bare mode: it reads the checkout and ``git ls-files``.
"""
from __future__ import annotations

import hashlib
import re
import subprocess
import tomllib
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

#: The GPL version 3 text this repository ships: the FSF's current text, with https URLs
#: (674 lines; byte-identical to https://www.gnu.org/licenses/gpl-3.0.txt as fetched on
#: 2026-11-17).
LICENSE_SHA256 = "3972dc9744f6499f0f9b2dbf76696f2ae7ad8af9b23dde66d6af86c9dfb36986"

SPDX = "GPL-3.0-or-later"

#: The CC BY 4.0 legal code this repository ships: Creative Commons' plain text (396 lines;
#: byte-identical to https://creativecommons.org/licenses/by/4.0/legalcode.txt as fetched
#: on 2026-11-19).
CC_BY_PATH = "LICENSES/CC-BY-4.0.txt"
CC_BY_SHA256 = "9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411"

#: The CC BY grant, in its own scope words: the only statement of a licence other than the
#: GPL that the check accepts. The match must begin at "this project" and the words before
#: it must be the grant's scope.
CC_BY_SCOPE = "the data, the figures drawn here and the documents made by "
CC_BY_GRANT = CC_BY_SCOPE + "this project are licensed under CC BY 4.0"
IS_CC_BY = re.compile(r"(?i)^CC\s+BY\s+4\.0\b")

#: The page that holds the GPL notice (the README's "Licence" section points at it).
LICENCE_PAGE = "docs/licensing.md"

#: Tracked text files read for licence statements, by suffix.
TEXT_SUFFIXES = (".md", ".py", ".toml", ".cff", ".txt", ".yaml", ".yml", ".sh", ".cfg",
                 ".rst")

#: Files that state another licence on purpose: the third-party page and the files
#: that carry a third-party notice (THIRD_PARTY.md lists each).
THIRD_PARTY_NOTICES = (
    "THIRD_PARTY.md",
    "src/entrovamp/models/encoder.py",       # BAMBOO's GPL-2.0-or-later notice
    "env/plumed_metatomic_gil.patch",        # LGPL-3.0-or-later label
)

#: This file plants the statements it tests the checker with.
SELF = "tests/test_licence.py"

#: A statement of the licence of this package / repository / code: the licence it names
#: is the group ``lic`` (" ... is licensed under X"), ``lic2`` ("Licensed under X" at the
#: start of a line) or ``adj`` ("EntroVAMP is X-licensed").
_SUBJECT = r"(?:(?:this|the)\s+(?:package|repository|project|code|software|program)|entrovamp)"
STATEMENT = re.compile(
    rf"\b{_SUBJECT}\b[^.]{{0,60}}?\b(?:is|are)\s+(?:licen[cs]ed|released|distributed|available)"
    rf"\s+under\s+(?P<lic>[^;,)\n]{{1,80}})"
    rf"|^\s*[>*#-]*\s*licen[cs]ed\s+under\s+(?P<lic2>[^;,)\n]{{1,80}})"
    rf"|\b{_SUBJECT}\b[^.]{{0,40}}?\b(?:is|are)\s+(?P<adj>[\w.+-]+)[- ]licen[cs]ed\b",
    re.I | re.M)
#: The licence named first is this repository's: the GNU General Public License, or GPL,
#: with no version or version 3 (GPL-2.0-only, "version 2" and "v2" are another licence).
_OTHER_VERSION = r"(?!,?\s*(?:version\s*|v)(?!3\b)\d)"
IS_GPL = re.compile(
    r"(?i)^(?:the\s+)?(?:terms\s+of\s+the\s+)?(?:a\s+)?"
    rf"(?:GNU\s+General\s+Public\s+License{_OTHER_VERSION}"
    rf"|(?:GNU\s+)?GPL(?:-3\.0(?:-or-later|\+)|v?3\+?)?(?![\w-]|\.\d){_OTHER_VERSION})")


def _flat(text: str) -> str:
    """Whitespace collapsed, so a notice reflowed over lines still matches."""
    return " ".join(text.split())


def _readme_licence_section() -> str:
    text = (REPO / "README.md").read_text()
    m = re.search(r"^## Licence\n(.*?)(?=^## |\Z)", text, flags=re.M | re.S)
    assert m, "README.md has no '## Licence' section"
    return m.group(1)


def _licence_notice() -> str:
    """The page that holds the GPL notice, whole."""
    return (REPO / LICENCE_PAGE).read_text()


def _tracked() -> list[str]:
    return subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout.split()


def _sentence_at(text: str, start: int, end: int) -> str:
    """The sentence around ``text[start:end]``: from the last full stop before it to
    the first one after it."""
    left = text.rfind(". ", 0, start)
    right = text.find(". ", end)
    return text[left + 2 if left >= 0 else 0: right + 1 if right >= 0 else len(text)]


def other_licence_statements(files: dict[str, str]) -> list[str]:
    """Every SPDX line or package-licence sentence in ``files`` (path -> text) that
    does not name GPL-3.0-or-later."""
    bad = []
    for rel, text in files.items():
        for n, line in enumerate(text.splitlines(), 1):
            m = re.search(r"SPDX-License-Identifier:\s*`?([^`\s]+)", line)
            if m and m.group(1) != SPDX:
                bad.append(f"{rel}:{n}: {line.strip()}")
        seen = set()
        for src in (text, _flat(text)):
            for m in STATEMENT.finditer(src):
                group = "lic" if m["lic"] else "lic2" if m["lic2"] else "adj"
                # the licence and the text after it, which may state its version
                lic = (m[group] if group == "adj"
                       else src[m.start(group):m.start(group) + 120]).strip(" `*")
                if IS_GPL.match(lic):
                    continue
                if group == "lic" and _is_the_cc_by_grant(src, m, lic):
                    continue
                sentence = _sentence_at(_flat(src), *_flat_span(src, m))
                if sentence not in seen:
                    seen.add(sentence)
                    bad.append(f"{rel}: {sentence}")
    return bad + scope_licence_claims(files)


def _is_the_cc_by_grant(src: str, m: re.Match, lic: str) -> bool:
    """A CC BY 4.0 statement in the grant's own words: the match begins at "this project",
    the words before it are the grant's scope, the matched text is the grant's, and the rest
    of its sentence does not extend it to the code ("..., and so is the code")."""
    if not IS_CC_BY.match(lic):
        return False
    flat = _flat(src)
    start, _ = _flat_span(src, m)
    grant_tail = CC_BY_GRANT[len(CC_BY_SCOPE):].lower()      # "this project are ... 4.0"
    if not (flat[:start].lower().endswith(CC_BY_SCOPE)
            and flat[start:start + len(grant_tail)].lower() == grant_tail):
        return False
    stop = flat.find(". ", start + len(grant_tail))
    rest = flat[start + len(grant_tail): stop if stop >= 0 else len(flat)]
    # the clause the grant opens: from the last ". ", ";" or ":" before its scope words
    scope_start = start - len(CC_BY_SCOPE)
    left = max(flat.rfind(". ", 0, scope_start), flat.rfind(";", 0, scope_start),
               flat.rfind(":", 0, scope_start))
    before = flat[left + 1 if left >= 0 else 0: scope_start]
    return not (_CODE_WORD.search(rest) or _CODE_WORD.search(before))


#: the subjects that are the code's, in a sentence that also grants CC BY
_CODE_WORD = re.compile(r"(?i)\b(?:code|package|repository|software|program|model\s+files)\b")
_VERB = (r"(?:(?:is|are)\s+(?:licen[cs]ed|released|distributed|available)"
         r"|(?:may|can)\s+be\s+(?:re)?used)\s+under\s+")
#: "the released (model) files / checkpoints / CV files ... are licensed under X": the GPL
_MODEL_FILES = re.compile(rf"(?i)\b(?:(?:released\s+(?:model\s+)?|model\s+)files|checkpoints"
                          rf"|CV\s+files)\b[^.]{{0,80}}?\b{_VERB}(?P<lic>[^;,)\n]{{1,80}})")
#: "data / figures / documents / records / arrays / trajectories ... are licensed under X":
#: X must be CC BY 4.0 or the GPL
_DATA = re.compile(rf"(?i)\b(?:data|figures|documents|records|arrays|trajectories)\b"
                   rf"[^.]{{0,80}}?\b{_VERB}(?P<lic>[^;,)\n]{{1,80}})")
#: the clause "... and the code under X": X must be the GPL
_CODE_UNDER = re.compile(r"(?i)\bthe\s+code\s+under\s+(?P<lic>[^;,)\n]{1,80})")
#: a licence slot that names a licence (not a path: "available under `data/released/`")
_LICENCE_NAME = re.compile(r"(?i)^(?:the\s+)?(?:GNU|GPL|LGPL|AGPL|CC|Creative\s+Commons|MIT"
                           r"|BSD|Apache|MPL|Mozilla|ISC|Unlicense|ASL|[\w.+-]+\s+licen[cs]e)")
#: "<subject> is <licence id>"
_ID = (r"(?P<id>CC[- ]?BY(?:[- ]SA)?(?:[- ]\d\.\d)?|CC0[\w.-]*|MIT|BSD[\w.-]*|Apache[\w.-]*"
       r"|(?:L|A)?GPL[\w.+-]*|MPL[\w.-]*|Unlicense)\b")
_IS_ID = re.compile(rf"(?i)\b(?P<subj>the\s+code|this\s+(?:package|repository|project)"
                    rf"|the\s+(?:package|repository|project)|entrovamp|the\s+data"
                    rf"|the\s+documents|the\s+figures|the\s+(?:released\s+)?(?:model\s+)?files)"
                    rf"\s+(?:is|are)\s+{_ID}")
_PUBLIC_DOMAIN = re.compile(r"(?i)\bpublic\s+domain\b")


def scope_licence_claims(files: dict[str, str]) -> list[str]:
    """Every sentence in ``files`` that states a licence its scope does not have: the
    released (model) files, checkpoints or CV files under anything but the GPL, and "the
    code under X" with X not the GPL; data, figures, documents, records, arrays or
    trajectories under anything but CC BY 4.0 or the GPL (a slot that names a path rather
    than a licence is not a claim); "<subject> is <licence id>" where the id is not the
    subject's (the GPL for the code, the package, the repository, the project, EntroVAMP and
    the files; CC BY 4.0 or the GPL for the data, figures and documents); any "public
    domain". The third-party notice files state their upstreams' licences and are not
    read here. [] when none."""
    bad = []
    for rel, text in files.items():
        if rel in THIRD_PARTY_NOTICES:
            continue
        flat = _flat(text)
        hits = []
        for pattern in (_MODEL_FILES, _CODE_UNDER):
            for m in pattern.finditer(flat):
                lic = m["lic"].strip(" `*")
                if _LICENCE_NAME.match(lic) and not IS_GPL.match(lic):
                    hits.append(m)
        for m in _DATA.finditer(flat):
            lic = m["lic"].strip(" `*")
            if not _LICENCE_NAME.match(lic):             # a path, not a licence
                continue
            if not (IS_GPL.match(lic) or IS_CC_BY.match(lic)):
                hits.append(m)
        for m in _IS_ID.finditer(flat):
            ident, subj = m["id"], m["subj"].lower()
            if re.search(r"(?i)licen[cs]ed$", ident):    # "X-licensed": STATEMENT's adj form
                continue
            data_like = subj.split()[-1] in ("data", "documents", "figures")
            if IS_GPL.match(ident) or (data_like and IS_CC_BY.match(ident.replace("-", " "))):
                continue
            hits.append(m)
        hits += list(_PUBLIC_DOMAIN.finditer(flat))
        for m in hits:
            sentence = _sentence_at(flat, m.start(), m.end())
            entry = f"{rel}: {sentence}"
            if entry not in bad:
                bad.append(entry)
    return bad


def _flat_span(src: str, m: re.Match) -> tuple[int, int]:
    """The span of a match of ``src`` in ``_flat(src)``."""
    start = len(_flat(src[:m.start()] + "x")) - 1
    return start, start + len(_flat(m.group(0)))


def test_license_is_the_gpl3_text():
    data = (REPO / "LICENSE").read_bytes()
    assert hashlib.sha256(data).hexdigest() == LICENSE_SHA256
    assert data.startswith(b"                    GNU GENERAL PUBLIC LICENSE\n"
                           b"                       Version 3, 29 June 2007\n")


def test_pyproject_declares_gpl3_or_later():
    project = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]
    assert project["license"] == SPDX
    assert project["license-files"] == ["LICENSE", "THIRD_PARTY.md"]
    licence_classifiers = [c for c in project.get("classifiers", [])
                           if c.startswith("License ::")]
    assert licence_classifiers == []
    # No second source of package metadata that could state another licence.
    for legacy in ("setup.py", "setup.cfg"):
        path = REPO / legacy
        assert not path.exists() or "licen" not in path.read_text().lower(), legacy


def test_cc_by_is_the_creative_commons_text():
    data = (REPO / CC_BY_PATH).read_bytes()
    assert hashlib.sha256(data).hexdigest() == CC_BY_SHA256
    assert data.startswith(b"Attribution 4.0 International\n")


def test_readme_names_both_grants_and_points_at_the_notice():
    """The README's Licence section is short: both grants, the two licence files, the
    third-party page and the page with the notice and the scopes."""
    section = _readme_licence_section()
    flat = _flat(section)
    assert len([ln for ln in section.strip().splitlines() if ln.strip()]) <= 5
    for phrase in ("GPL-3.0-or-later (`LICENSE`)", f"`{CC_BY_PATH}`", "`THIRD_PARTY.md`",
                   LICENCE_PAGE, CC_BY_GRANT):
        assert phrase in flat, phrase


def test_readme_carries_the_or_later_notice():
    """The notice is on docs/licensing.md (the README's Licence section points there)."""
    section = _flat(_licence_notice())
    for phrase in (
        f"SPDX-License-Identifier: `{SPDX}`",
        "Copyright (C) 2026 the EntroVAMP authors",
        "under the terms of the GNU General Public License as published by the Free "
        "Software Foundation, either version 3 of the License, or (at your option) any "
        "later version.",
        "WITHOUT ANY WARRANTY",
        "The licence text is `LICENSE`.",
        "`THIRD_PARTY.md`",
        "`figures/reference/`",
    ):
        assert phrase in section, phrase


def test_only_this_repository_licence_file_is_tracked():
    files = _tracked()
    licence_files = [f for f in files
                     if re.match(r"(LICEN[CS]E|COPYING)", Path(f).name, flags=re.I)]
    assert licence_files == ["LICENSE"], licence_files
    # LICENSES/ (the REUSE layout) holds the CC BY text and nothing else
    assert [f for f in files if f.startswith("LICENSES/")] == [CC_BY_PATH]


def test_no_other_licence_is_stated_for_the_package():
    texts = {rel: (REPO / rel).read_text(errors="replace") for rel in _tracked()
             if (rel.endswith(TEXT_SUFFIXES) or rel in THIRD_PARTY_NOTICES)
             and rel not in (SELF, CC_BY_PATH)}       # a licence's own text, held by sha256
    bad = other_licence_statements(texts)
    assert bad == [], "another licence stated for the package:\n" + "\n".join(bad)


def test_the_statement_check_tells_a_dependency_from_the_package():
    """The check itself: a dependency's licence passes, the package's fails."""
    assert other_licence_statements(
        {"data/README.md": "The trainer imports lightning. lightning is distributed "
                           "under Apache-2.0, as its metadata states."}) == []
    assert other_licence_statements(
        {"docs/data.md": "This package is released under the MIT License."})
    assert other_licence_statements(
        {"README.md": "The package is licensed under CC0-1.0."})
    assert other_licence_statements(
        {"src/x.py": "# SPDX-License-Identifier: MIT"})
    assert other_licence_statements(
        {"README.md": "This repository is licensed under the GNU General Public "
                      "License, version 3 or later."}) == []
    assert other_licence_statements(
        {"README.md": "EntroVAMP is licensed under GPL-3.0-or-later."}) == []
    for planted in ("EntroVAMP is MIT-licensed.",
                    "Licensed under the MIT License.\n",
                    "EntroVAMP is licensed under the MIT License.",
                    "This code is MIT licensed.",
                    "The package is licensed under the MIT License, not the GNU General "
                    "Public License."):
        assert other_licence_statements({"README.md": planted}), planted


def test_the_statement_check_accepts_the_cc_by_grant_only_in_its_words():
    """The CC BY 4.0 grant for the data, the figures drawn here and the documents passes,
    in the grant's scope words, wrapped or not; CC BY for the code, the package or the
    repository fails, and so does another licence for the package beside it."""
    for ok in (f"The {CC_BY_GRANT[4:]}.",
               "The code is licensed under GPL-3.0-or-later; the data, the figures drawn here\n"
               "and the documents made by this project are licensed under CC BY 4.0 "
               "(`LICENSES/CC-BY-4.0.txt`)."):
        assert other_licence_statements({"README.md": ok}) == [], ok
    for bad in ("EntroVAMP is MIT-licensed.",
                "The code is licensed under CC BY 4.0.",
                "This package is released under CC BY 4.0.",
                "This repository is licensed under CC BY 4.0.",
                "EntroVAMP is licensed under CC BY 4.0.",
                "The code and the data, the figures drawn here and the documents made by "
                "this project are licensed under CC BY 4.0.",
                "The documents made by this project are licensed under CC BY 4.0.",
                "The data, the figures drawn here and the documents made by this project "
                "are licensed under the MIT License.",
                f"The {CC_BY_GRANT[4:]}, and so is the code.",
                "Licensed under CC BY 4.0.\n",
                "EntroVAMP is CC-BY-licensed."):
        assert other_licence_statements({"README.md": bad}), bad


def test_the_scope_check_flags_a_licence_its_scope_does_not_have():
    """The scopes of the two grants: a licence a scope does not have is flagged; the
    repository's true texts pass, and so does a sentence whose "under" names a path."""
    for bad in ("The code is CC BY 4.0.",
                "All files are in the public domain.",
                "The model files are licensed under CC BY 4.0.",
                "Data are released under GPL-2.0.",
                "The released files are distributed under the MIT License.",
                "The figures are licensed under CC BY-SA 4.0.",
                "The documents are CC0.",
                "This repository is MIT.",
                "EntroVAMP is BSD-3-Clause.",
                "The trajectories in data/tiny are licensed under the MIT License.",
                "The released files are CC BY 4.0.",
                "The checkpoints are licensed under CC BY 4.0.",
                "The CV files are licensed under CC BY 4.0.",
                "The records are released under CC0.",
                "The figures may be reused under CC BY-NC 4.0.",
                "The data are licensed under CC BY 4.0 and the code under MIT."):
        assert scope_licence_claims({"README.md": bad}), bad
        assert other_licence_statements({"README.md": bad}), bad
    for ok in ("The code and the released files are licensed under GPL-3.0-or-later.",
               "The data are licensed under CC BY 4.0.",
               "The documents are CC BY 4.0.",
               "The released files are distributed under the GNU General Public License, "
               "version 3 or later, as the code is.",
               "lightning is distributed under Apache-2.0.",
               "MACE-MH-1 is distributed by its authors under the ASL licence.",
               "The source code is licensed under GPL-3.0-or-later.",
               "The released model files are offered under GPL-3.0-or-later as the code is.",
               "The released files are available under `data/released/`.",
               "The figure data are available under `figures/<dir>/figdata/`.",
               "The documents are released under `docs/` and each README.",
               "The data are licensed under CC BY 4.0 and the code under GPL-3.0-or-later."):
        assert scope_licence_claims({"README.md": ok}) == [], ok
    true_texts = {rel: (REPO / rel).read_text() for rel in
                  ("README.md", LICENCE_PAGE, "data/README.md", "docs/data.md")}
    assert scope_licence_claims(true_texts) == []


def test_the_checks_find_nothing_in_the_tracked_markdown():
    """Both checks over every tracked Markdown file, THIRD_PARTY.md included for the scope
    check: no hit (a true sentence they flag is a fault of the pattern)."""
    md = {rel: (REPO / rel).read_text() for rel in _tracked() if rel.endswith(".md")}
    assert other_licence_statements(md) == []
    assert scope_licence_claims({f"{rel} (scoped)": t for rel, t in md.items()}) == []


@pytest.mark.parametrize("statement", [
    "This program is distributed under the terms of the GNU General Public License, "
    "version 3.",
    "EntroVAMP is free software; it is released under the GNU GPL v3 or later.",
    "EntroVAMP is GPL-licensed.",
    "The code is available under a GPL-3.0-or-later licence.",
    "This package is released under GPLv3+.",
    "This program is distributed under the GNU General Public License, version 3 or (at "
    "your option) any later version.",
])
def test_the_statement_check_passes_a_gpl_wording(statement):
    assert other_licence_statements({"README.md": statement}) == []


@pytest.mark.parametrize("statement", [
    "EntroVAMP is MIT-licensed.",
    "Licensed under the MIT License.\n",
    "This program is released under the BSD licence.",
    "EntroVAMP is licensed under GPL-2.0-only.",
    "The code is available under the GNU GPL-2.0.",
    "EntroVAMP is licensed under the GNU Lesser General Public License.",
    "This package is distributed under the terms of the LGPL.",
    "This program is distributed under the GNU General Public License, version 2.",
    "EntroVAMP is licensed under the GNU General Public License v2 only.",
    "The code is released under the GPL version 2.",
])
def test_the_statement_check_flags_another_licence(statement):
    assert other_licence_statements({"README.md": statement}), statement


# ------------------------------------------- the code compiled into the released CV files
#: the three released CV files (TorchScript archives) and the third-party code they carry
CV_FILES = ("checkpoints/enhanced_sampling/cv/agi380/cv_agi_mh1_alpha.pt",
            "checkpoints/enhanced_sampling/cv/agi380/cv_agi_mh1_cubic.pt",
            "checkpoints/enhanced_sampling/cv/agi380/cv_agi_mh1_hcp.pt")
#: member folder -> (the notice's heading in THIRD_PARTY.md, the wheel and its licence file)
COMPILED = {
    "__torch__/metatomic/torch/": (
        "### metatomic-torch 0.1.17", "metatomic-torch", "licenses/LICENSE"),
    "__torch__/torch/": ("### PyTorch 2.6.0", "torch", "LICENSE"),
}


def _notice(heading: str) -> str:
    """The verbatim block under ``heading`` in THIRD_PARTY.md."""
    text = (REPO / "THIRD_PARTY.md").read_text()
    block = text.split(heading, 1)[1].split("```text\n", 1)[1]
    return block.split("\n```", 1)[0]


def test_committed_the_cv_files_compiled_code_has_its_row_and_notice():
    """Each released CV file carries metatomic-torch's and PyTorch's compiled code; the
    third-party page names both, where they are and their copyright, and reproduces each
    BSD 3-Clause notice in full (a redistribution in binary form must)."""
    import zipfile
    page = _flat((REPO / "THIRD_PARTY.md").read_text())
    for rel in CV_FILES:
        names = zipfile.ZipFile(REPO / "data" / "released" / rel).namelist()
        for folder in COMPILED:
            assert any(f"/code/{folder}" in n for n in names), (rel, folder)
    for folder, (heading, _, _) in COMPILED.items():
        assert f"code/{folder}" in page, folder
        notice = _notice(heading)
        assert "Redistributions in binary form must reproduce the above copyright" in notice
        assert "BSD 3-Clause" in page
    assert "Copyright (c) 2025, metatomic developers" in _notice("### metatomic-torch 0.1.17")
    assert _notice("### PyTorch 2.6.0").startswith("From PyTorch:\n\nCopyright (c) 2016-")
    assert "metatomic-torch's model wrapper" in _flat(_licence_notice())
    assert "apart from the metatomic-torch wrapper" in _flat(
        (REPO / "data" / "README.md").read_text())


def test_committed_the_notices_are_the_installed_wheels_text():
    """The reproduced notices are the wheels' licence files, verbatim (PyTorch's: its first
    section, the licence of PyTorch itself)."""
    from importlib import metadata
    for _folder, (heading, dist, rel) in COMPILED.items():
        try:
            d = metadata.distribution(dist)
        except metadata.PackageNotFoundError:            # both are dependencies
            raise AssertionError(f"{dist} is not installed") from None
        f = next(f for f in d.files if f.as_posix().endswith(f".dist-info/{rel}"))
        lic = Path(d.locate_file(f)).read_text()
        if dist == "torch":
            lines = lic.splitlines()
            end = next(i for i, ln in enumerate(lines)
                       if ln.strip() == "POSSIBILITY OF SUCH DAMAGE.")
            lic = "\n".join(lines[:end + 1])
        assert _notice(heading) == lic.rstrip("\n").rstrip(), dist
