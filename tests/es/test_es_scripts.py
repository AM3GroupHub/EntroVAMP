"""The three scripts an enhanced-sampling experiment's run/ leans on, on synthetic input.

* scripts/compare_plumed_decks.py -- is a transcribed deck the deck that ran?
* scripts/compare_expected.py     -- does a regenerated expected/*.json agree with the
                                     committed one, and with the published record?
* scripts/check_plumed_export.py  -- its --expect / --record helpers (the driver half
                                     needs a PLUMED build and runs in
                                     tests/es/test_experiment_es_agi.py on the data root).
"""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


decks = _script("compare_plumed_decks")
cmp = _script("compare_expected")
chk = _script("check_plumed_export")

ARCHIVED = """\
# a long comment block
UNITS LENGTH=A ENERGY=eV TIME=ps

h: METATOMIC MODEL=cv_model.pt SPECIES1=1-500 SPECIES_TO_TYPES=13 DEVICE=cuda
metad: METAD ARG=h PACE=25 HEIGHT=0.1 SIGMA=0.002000 BIASFACTOR=100 TEMP=750 FILE=HILLS
PRINT ARG=h,metad.bias FILE=COLVAR STRIDE=100
"""
WRITTEN = """\
# HEIGHT = 0.1 eV
UNITS LENGTH=A ENERGY=eV TIME=ps
h: METATOMIC MODEL=cv_model.pt SPECIES1=1-500 SPECIES_TO_TYPES=13 DEVICE=cuda
metad: METAD ARG=h PACE=25 HEIGHT=0.1000 SIGMA=0.0020000 BIASFACTOR=100 TEMP=750 FILE=HILLS
PRINT ARG=h,metad.bias FILE=COLVAR STRIDE=100
"""


def test_decks_that_differ_only_in_comments_and_number_spelling_agree():
    assert decks.differences(WRITTEN, ARCHIVED) == []


@pytest.mark.parametrize("edit,needle", [
    (("HEIGHT=0.1000", "HEIGHT=0.0646"), "HEIGHT"),         # the k_B T default
    (("SIGMA=0.0020000", "SIGMA=0.004"), "SIGMA"),           # the pet-mad width
    ((" FILE=COLVAR STRIDE=100", " FILE=COLVAR STRIDE=100 FMT=%22.16f"), "FMT"),
    (("PRINT ARG", "FLUSH STRIDE=500\nPRINT ARG"), "FLUSH"),
    (("DEVICE=cuda", "DEVICE=cpu"), "DEVICE"),
])
def test_a_changed_value_keyword_or_action_is_a_difference(edit, needle):
    diffs = decks.differences(WRITTEN.replace(*edit), ARCHIVED)
    assert diffs and any(needle in d for d in diffs), diffs


def test_continuation_blocks_and_label_keywords_are_one_directive():
    a = "METAD ...\n LABEL=metad\n ARG=h PACE=25\n...\n"
    b = "metad: METAD ARG=h PACE=25\n"
    assert decks.differences(a, b) == []


def _doc(**measured):
    doc = {"_source": "x", "onset": {"s1": {"cv_raw": 90.8}},
           "temperature_audit": {"0": {"n": 836, "mean": 752.35}},
           "tolerance": {"onset.*.*": 0.2, "temperature_audit.*.mean": 1.0},
           "published": {"onset": {"s1": {"cv_raw": 90.8}},
                         "temperature_audit": {"0": {"mean": 752.4}}}}
    for k, v in measured.items():
        doc[k] = v
    return doc


def test_compare_expected_is_exact_and_ignores_the_published_tolerances():
    """Regenerated vs committed is the same code on the same data: a 0.1 ps onset shift
    is inside the published 0.2 ps tolerance and must STILL be caught, as must a sd
    moved by the other ddof (0.02 K, far inside the published 2 K)."""
    committed = _doc()
    assert cmp.compare(_doc(), committed) == []
    for change in (dict(onset={"s1": {"cv_raw": 90.9}}),
                   dict(temperature_audit={"0": {"n": 836, "mean": 752.37}}),
                   dict(temperature_audit={"0": {"n": 835, "mean": 752.35}})):
        assert cmp.compare(_doc(**change), committed), change
    missing = _doc(onset={})
    assert any("missing" in p for p in cmp.compare(missing, committed))
    # the tolerance and published blocks are not measurements
    loose = _doc()
    loose["tolerance"] = {}
    loose["published"] = {}
    assert cmp.compare(loose, committed) == []


def test_compare_published_reports_every_published_leaf():
    lines, problems = cmp.compare_published(_doc())
    assert len(lines) == 2 and problems == []
    bad = _doc(temperature_audit={"0": {"n": 836, "mean": 755.0}})
    _lines, problems = cmp.compare_published(bad)
    assert problems and "temperature_audit.0.mean" in problems[0]
    orphan = _doc()
    orphan["published"]["onset"]["s9"] = {"cv_raw": 1.0}
    _lines, problems = cmp.compare_published(orphan)
    assert any("nothing measured" in p for p in problems)


def test_the_published_report_keeps_its_words(tmp_path, capsys):
    """The comparison lines of scripts/compare_expected.py; --record must not change them."""
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(_doc()))
    assert cmp.main(["--published", str(path)]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == ("ok   onset.s1.cv_raw                          measured "
                      "                  90.8 published         90.8  diff +0  tol 0.2")
    assert out[-1] == "2/2 published value(s) reproduced"


def _record_doc():
    """A file whose measured values sit beside a labelled research record, with a
    tolerance of its own that differs from the published one."""
    doc = _doc()
    doc["research_record"] = {
        "label": "values of the research notes, not printed: a labelled record",
        "sources": {"onset": "a note"},
        "tolerance": {"onset.*.*": 0.05, "temperature_audit.*.mean": 0.5},
        "onset": {"s1": {"cv_raw": 90.8}},
        "temperature_audit": {"0": {"mean": 752.4}},
    }
    return doc


def test_compare_record_checks_every_value_of_the_named_block(tmp_path, capsys):
    lines, problems = cmp.compare_record(_record_doc(), "research_record")
    assert problems == [] and len(lines) == 2
    assert all(" record " in ln and " published " not in ln for ln in lines)
    # label, sources and tolerance are not values
    assert not any(k in ln for ln in lines for k in ("label", "sources", "tolerance"))
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(_record_doc()))
    assert cmp.main(["--record", "research_record", str(path)]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == \
        "2/2 research-record value(s) reproduced"


def test_compare_record_uses_the_blocks_own_tolerance():
    """0.07 ps is inside the published 0.2 but outside the record's 0.05: caught."""
    doc = _record_doc()
    doc["onset"] = {"s1": {"cv_raw": 90.87}}
    assert cmp.compare_published(doc)[1] == []
    _lines, problems = cmp.compare_record(doc, "research_record")
    assert len(problems) == 1 and problems[0].startswith("FAIL onset.s1.cv_raw")


def test_compare_record_catches_a_moved_value_and_a_value_with_no_measurement():
    moved = _record_doc()
    moved["research_record"]["temperature_audit"]["0"]["mean"] = 753.4
    _lines, problems = cmp.compare_record(moved, "research_record")
    assert problems and "temperature_audit.0.mean" in problems[0]
    orphan = _record_doc()
    orphan["research_record"]["onset"]["s9"] = {"cv_raw": 1.0}
    _lines, problems = cmp.compare_record(orphan, "research_record")
    assert any(p.startswith("onset.s9.cv_raw: record 1.0, nothing measured") for p in problems)
    # the block is never compared with itself: with nothing measured beside it, every
    # value is a problem
    alone = {"research_record": _record_doc()["research_record"]}
    lines, problems = cmp.compare_record(alone, "research_record")
    assert lines == [] and len(problems) == 2


def test_compare_record_that_compares_nothing_says_so_and_fails(tmp_path, capsys):
    empty = _record_doc()
    empty["research_record"] = {"label": "x", "sources": {}, "tolerance": {}}
    lines, problems = cmp.compare_record(empty, "research_record")
    assert lines == [] and problems == ["research_record: no value to compare"]
    path = tmp_path / "doc.json"
    path.write_text(json.dumps(empty))
    assert cmp.main(["--record", "research_record", str(path)]) == 1
    out = capsys.readouterr().out
    assert "0/0 research-record value(s) reproduced; 1 problem(s)" in out
    assert "research_record: no value to compare" in out
    # no such block, and a block with no label
    assert cmp.compare_record(_doc(), "research_record")[1] == \
        ["research_record: the file has no such block"]
    unlabelled = _record_doc()
    del unlabelled["research_record"]["label"]
    lines, problems = cmp.compare_record(unlabelled, "research_record")
    assert len(lines) == 2 and problems == ["research_record: no label (a record says what it is)"]
    with pytest.raises(SystemExit):
        cmp.main(["--record", "published", str(path)])


def test_the_driver_check_compares_records_and_refuses_a_missing_reference(tmp_path):
    ref = tmp_path / "expected.json"
    ok, detail = chk.compare_expected(1.0, ref, "cv_reference.frame0", 2e-16)
    assert not ok and "no reference file" in detail
    ref.write_text(json.dumps({"keep": 3, "cv_reference": {"other": 1}}))
    ok, detail = chk.compare_expected(1.0, ref, "cv_reference.frame0", 2e-16)
    assert not ok and "--record" in detail
    chk.record_expected(1.25, ref, "cv_reference.frame0")
    data = json.loads(ref.read_text())
    assert data["keep"] == 3 and data["cv_reference"]["other"] == 1   # merged, not replaced
    assert chk.compare_expected(1.25, ref, "cv_reference.frame0",
                                2e-16)[0]
    ulp = 2.220446049250313e-16
    assert chk.compare_expected(1.25 + ulp, ref,
                                "cv_reference.frame0", 2e-16)[0] is False


def test_exact_mode_holds_a_transcription_to_the_archives_spelling():
    """The numeric diff accepts SIGMA=0.0020000 for 0.002000; a transcription may not."""
    archived_spelling = WRITTEN.replace("HEIGHT=0.1000", "HEIGHT=0.1").replace(
        "SIGMA=0.0020000", "SIGMA=0.002000")
    assert decks.token_differences(archived_spelling, ARCHIVED) == []
    diffs = decks.token_differences(WRITTEN, ARCHIVED)
    assert len(diffs) == 1 and "SIGMA=0.0020000" in diffs[0] and "HEIGHT=0.1000" in diffs[0]
    assert decks.differences(WRITTEN, ARCHIVED) == []          # numerically equal


def test_write_plumed_writes_a_literal_sigma_and_height_verbatim(tmp_path):
    from entrovamp.cv import write_plumed
    base = {"model": "cv.pt", "species": {"SPECIES1": "1-8"}, "species_to_types": [13],
            "temperature": 750, "label": "h"}
    text = write_plumed(dict(base, sigma="0.002000", height="0.1"),
                        tmp_path / "a.dat").read_text()
    assert "HEIGHT=0.1 SIGMA=0.002000 " in text
    text = write_plumed(dict(base, sigma=0.002), tmp_path / "b.dat").read_text()
    assert "HEIGHT=0.0646 SIGMA=0.0020000 " in text               # the k_B T rule
    for bad in ("zero", "-0.002", "0"):
        with pytest.raises(ValueError):
            write_plumed(dict(base, sigma=bad), tmp_path / "c.dat")


@pytest.mark.parametrize("bad", [" 0.002", "0.002 ", "inf", "nan", "1_0", "0x1p-3",
                                 "+", ".", "1e", "", float("inf"), float("nan"), True])
def test_a_literal_that_would_break_the_deck_is_refused(tmp_path, bad):
    """A STRING is written verbatim, so float() accepting it is not enough: " 0.002"
    writes `SIGMA= 0.002` (two tokens), and "inf" / "1_0" parse in Python, not PLUMED.
    Non-finite numbers are refused too."""
    from entrovamp.cv import write_plumed
    base = {"model": "cv.pt", "species": {"SPECIES1": "1-8"}, "species_to_types": [13],
            "temperature": 750, "label": "h", "sigma": 0.002}
    for key in ("sigma", "height"):
        with pytest.raises(ValueError):
            write_plumed(dict(base, **{key: bad}), tmp_path / "d.dat")


@pytest.mark.parametrize("good", ["5e-3", "0.002000", ".5", "2.", "+0.1", "1E-2"])
def test_a_plain_literal_is_kept_as_spelled(tmp_path, good):
    """YAML reads an exponent without a point (5e-3) as a STRING; it is a valid PLUMED
    literal and is written as spelled."""
    import yaml
    from entrovamp.cv import write_plumed
    assert isinstance(yaml.safe_load("x: 5e-3")["x"], str)
    base = {"model": "cv.pt", "species": {"SPECIES1": "1-8"}, "species_to_types": [13],
            "temperature": 750, "label": "h"}
    text = write_plumed(dict(base, sigma=good), tmp_path / "e.dat").read_text()
    assert f" SIGMA={good} " in text
