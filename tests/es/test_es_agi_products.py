"""experiments/es_agi: the products of the 44 GNN runs as the paper defines them.

The product of a run is read from its stacking sequence (analysis/stacking.py over five
frames 5-50 ps after first conversion) by analysis/products.py: beta if the unit is all
h, gamma if all c, stacking-disordered otherwise, none if the run never converts. The
a-CNA class at first conversion (census.py's ``c_product``) is the OLDER definition and
differs on exactly two runs.

Bare clone (``test_committed_*``): the committed expected/agi_es380.json -- its
``stacking`` block equals the research records (transcribed below with their sources),
its ``products`` follow from that block and the first conversions by the rule, the
h_alpha tally is the manuscript's table row, and ``published`` holds only numbers the
manuscript prints.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import yaml

from _es import load_analysis

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
EXPECTED = json.loads((EXP / "expected" / "agi_es380.json").read_text())
CONFIG = yaml.safe_load((EXP / "configs" / "census.yaml").read_text())
SPEC = yaml.safe_load((EXP / "system.yaml").read_text())
ARMS_BY_CV = SPEC["es"]["arms"]

pr = load_analysis("es_agi", "products")
st = load_analysis("es_agi", "stacking")

#: The research records of every run: (call, repeat_unit_seen, h_fraction,
#: frames_agreeing, ramsdell), transcribed from three stacking records of the authors'
#: research code: R (the first 32 runs), W (18 sd h_alpha runs) and H (all 20 h_alpha
#: runs). halpha_s1-s8 are in all three, s9-s19 in W and H, and every shared run's
#: records agree.
RECORDS = {
    "halpha_s1": ("ok", "cchh", 0.5, "5/5", "12R"),                          # R
    "halpha_s2": ("ok", "c", 0.0, "5/5", "3C"),                              # R
    "halpha_s3": ("ok", "chhchhhh", 0.75, "5/5", "24R"),                     # R
    "halpha_s4": ("ok", "cchhchch", 0.5, "5/5", "24R"),                      # R
    "halpha_s5": ("ok", "cchh", 0.5, "5/5", "12R"),                          # R
    "halpha_s6": ("ok", "cchh", 0.5, "5/5", "12R"),                          # R
    "halpha_s7": ("ok", "cchh", 0.5, "5/5", "12R"),                          # R
    "halpha_s8": ("ok", "ccchhchh", 0.5, "5/5", "24R"),                      # R
    "halpha_s9": ("ok", "cchh", 0.5, "5/5", "12R"),                          # W
    "halpha_s10": ("ok", "cchh", 0.5, "5/5", "12R"),                         # W
    "halpha_s11": ("ok", "cchcchhh", 0.5, "5/5", "8H"),                      # W
    "halpha_s12": ("ok-noisy", "cccchcch", 0.25, "4/5", "24R"),              # W
    "halpha_s13": ("ok", "cchh", 0.5, "5/5", "12R"),                         # W
    "halpha_s14": ("ok", "cccccchh", 0.25, "5/5", "8H"),                     # W
    "halpha_s15": ("ok", "cccchcch", 0.25, "5/5", "24R"),                    # W
    "halpha_s16": ("ok", "cchh", 0.5, "5/5", "12R"),                         # W
    "halpha_s17": ("ok", "cccccchh", 0.25, "5/5", "8H"),                     # W
    "halpha_s18": ("ok", "ccchchhh", 0.5, "5/5", "24R"),                     # W
    "halpha_s19": ("ok", "cchcchhh", 0.5, "5/5", "8H"),                      # W
    "halpha_s20": ("ok", "h", 1.0, "5/5", "2H"),                             # H
    "path_hcp_s1": ("ok-noisy", "ccchhchh", 0.5, "5/5", "24R"),              # R
    "path_hcp_s2": ("ok", "cchh", 0.5, "5/5", "12R"),                        # R
    "path_hcp_s3": ("axis-not-close-packed", "c", 0.0, "4/5", "3C"),         # R
    "path_hcp_s4": ("ok-noisy", "c", 0.0, "5/5", "3C"),                      # R
    "path_hcp_s5": ("ok", "c", 0.0, "5/5", "3C"),                            # R
    "path_hcp_s6": ("ok", "cchh", 0.5, "5/5", "12R"),                        # R
    "path_hcp_s7": ("disordered_3d", "cccchcch", 0.25, "5/5", "24R"),        # R
    "path_hcp_s8": ("axis-not-close-packed", "cchh", 0.5, "2/5", "12R"),     # R
    "path_hcp_s9": ("ok", "ch", 0.5, "5/5", "4H"),                           # R
    "path_hcp_s10": ("ok", "cchh", 0.5, "5/5", "12R"),                       # R
    "path_hcp_s11": ("ok", "h", 1.0, "5/5", "2H"),                           # R
    "path_hcp_s12": ("ok", "cchh", 0.5, "5/5", "12R"),                       # R
    "path_hcp_s13": ("ok", "cchh", 0.5, "5/5", "12R"),                       # R
    "path_hcp_s14": ("ok", "cchh", 0.5, "5/5", "12R"),                       # R
    "path_hcp_s15": ("ok", "cchh", 0.5, "4/5", "12R"),                       # R
    "path_hcp_s16": ("ok", "cccchcch", 0.25, "5/5", "24R"),                  # R
    "path_hcp_s17": ("disordered_3d", "ccccchch", 0.25, "5/5", "24R"),       # R
    "path_hcp_s18": ("ok", "cchh", 0.5, "5/5", "12R"),                       # R
    "path_hcp_s19": ("ok", "cchhhhhh", 0.75, "5/5", "24R"),                  # R
    "path_hcp_s20": ("axis-not-close-packed", "c", 0.0, "4/5", "3C"),        # R
    "path_cubic_s1": ("ok", "ccchhchh", 0.5, "5/5", "24R"),                  # R
    "path_cubic_s2": ("ok", "ccchhhch", 0.5, "5/5", "24R"),                  # R
    "path_cubic_s3": ("ok", "cccchhhh", 0.5, "5/5", "24R"),                  # R
    "path_cubic_s4": ("ok", "cccccchh", 0.25, "4/5", "8H"),                  # R
}
FIELDS = ("call", "unit", "h_fraction", "frames_agreeing", "ramsdell")

#: What the manuscript prints (the manuscript repository, read at 2233421, 2026-11-29),
#: each value with where. SI = Supplemental_Material.tex, tab:es_products, the row "GNN"
#: (columns stacking-disordered, beta, gamma, no conversion); MAIN = main.tex. The paper
#: prints nothing of the 24 path-CV runs.
MANUSCRIPT = {
    "products_by_cv.h_alpha.sd": (18, "SI tab:es_products; MAIN 'stacking-disordered AgI 18 times'"),
    "products_by_cv.h_alpha.beta": (1, "SI tab:es_products; MAIN 'beta- and gamma-AgI once each'"),
    "products_by_cv.h_alpha.gamma": (1, "SI tab:es_products; MAIN 'beta- and gamma-AgI once each'"),
    "products_by_cv.h_alpha.none": (0, "SI tab:es_products"),
    "runs_by_cv.h_alpha": (20, "MAIN Methods 'we conducted 20 independent 1 ns trajectories "
                               "biasing h_alpha'; MAIN 'Across 20 independent runs biasing "
                               "h_alpha'; SI tab:es 'Runs of 1 ns'"),
}

#: The measured table, (sd, beta, gamma, none) per biased CV: the h_alpha row is the
#: paper's; the two path rows are measured and recorded, not printed by the paper.
MEASURED_TABLE = {"h_alpha": (18, 1, 1, 0), "path alpha->beta": (14, 1, 2, 3),
                  "path alpha->gamma": (4, 0, 0, 0)}


def _leaves(d, prefix=""):
    out = {}
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        out.update(_leaves(v, key) if isinstance(v, dict) else {key: v})
    return out


def _compare_expected():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "compare_expected", REPO / "scripts" / "compare_expected.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _table(products: dict) -> dict:
    """products (arm -> class) counted per biased CV, here, in the table's order."""
    return {cv: tuple(sum(1 for a in arms if products[a] == c)
                      for c in ("sd", "beta", "gamma", "none"))
            for cv, arms in ARMS_BY_CV.items()}


def _verdict(entry: dict) -> dict:
    """A committed stacking entry as the verdict fields product_class reads."""
    return {"call": entry["call"], "repeat_unit_seen": entry["unit"],
            "repeat_unit": entry["unit"] if entry["call"] == "ok" else None}


# ------------------------------------------------------------------ bare clone
def test_committed_the_config_parses_and_names_the_rule_and_the_window():
    assert CONFIG["out"] == "expected/agi_es380.json"
    conv = EXPECTED["conventions"]
    assert conv == CONFIG["conventions"]
    for word in ("linspace(conv + 5, min(conv + 50, t_end - 1), 5)",
                 "Supplemental_Material.tex",
                 "between 5 and 50 ps after the first conversion"):
        assert word in conv["stacking_window"], word
    for word in ("repeat_unit_seen", "every letter is h", "every letter is c",
                 "converted run with no unit is an error"):
        assert word in conv["product"], word


def test_committed_the_stacking_block_is_the_research_records():
    """Every run's committed stacking entry equals the research record (transcribed
    above), field for field; units compared as strings AND by their direction-free
    class. halpha_s1-s8, in all three records, agree (checked on the sources by the
    archive test)."""
    stk = EXPECTED["stacking"]
    assert list(stk) == [a for arms in ARMS_BY_CV.values() for a in arms] == list(RECORDS)
    for arm, rec in RECORDS.items():
        got = stk[arm]
        assert set(got) == {"call", "unit", "unit_class", "ramsdell", "h_fraction",
                            "frames_agreeing"}, arm
        assert tuple(got[f] for f in FIELDS) == rec, (arm, got)
        assert got["unit_class"] == st.unit_class(rec[1]), arm
        # the h fraction is the unit's own count of h
        assert got["h_fraction"] == rec[1].count("h") / len(rec[1]), arm
    # mirror strings: path_cubic_s2's ccchhhch is the class ccchchhh (halpha_s18's unit)
    assert stk["path_cubic_s2"]["unit"] == "ccchhhch"
    assert stk["path_cubic_s2"]["unit_class"] == stk["halpha_s18"]["unit_class"] == "ccchchhh"


def test_committed_the_tallies_are_the_papers():
    """products follow from the committed stacking and first conversions by the rule,
    and counted over the 20 h_alpha runs they are tab:es_products' GNN row and the main
    text's 18 / 1 / 1 (beta = halpha_s20, gamma = halpha_s2); the path rows are measured,
    not printed."""
    arms = EXPECTED["arms"]
    products = EXPECTED["products"]
    assert list(products) == list(EXPECTED["stacking"])
    for arm, cls in products.items():
        assert cls == pr.product_class(arms[arm]["conv_ps"], _verdict(EXPECTED["stacking"][arm]))
    assert _table(products) == MEASURED_TABLE
    assert {cv: tuple(row[c] for c in ("sd", "beta", "gamma", "none"))
            for cv, row in EXPECTED["products_by_cv"].items()} == MEASURED_TABLE
    assert EXPECTED["runs_by_cv"] == {"h_alpha": 20, "path alpha->beta": 20,
                                      "path alpha->gamma": 4, "total": 44}
    halpha = ARMS_BY_CV["h_alpha"]
    assert [a for a in halpha if products[a] == "beta"] == ["halpha_s20"]
    assert [a for a in halpha if products[a] == "gamma"] == ["halpha_s2"]
    assert sum(products[a] == "sd" for a in halpha) == 18


def test_committed_noisy_and_3d_disordered_calls_keep_their_unit():
    """repeat_unit is None unless the call is ok; the product is read from
    repeat_unit_seen, so these runs stay in the count."""
    stk, products = EXPECTED["stacking"], EXPECTED["products"]
    cases = {"halpha_s12": ("ok-noisy", "cccchcch", "sd"),
             "path_hcp_s1": ("ok-noisy", "ccchhchh", "sd"),
             "path_hcp_s4": ("ok-noisy", "c", "gamma"),
             "path_hcp_s7": ("disordered_3d", "cccchcch", "sd"),
             "path_hcp_s17": ("disordered_3d", "ccccchch", "sd")}
    for arm, (call, unit, cls) in cases.items():
        assert (stk[arm]["call"], stk[arm]["unit"], products[arm]) == (call, unit, cls), arm
    # on a verdict as stacking.verdict writes it: repeat_unit None, the unit only seen
    for call, unit, cls in (("ok-noisy", "c", "gamma"), ("disordered_3d", "cccchcch", "sd"),
                            ("ok-noisy", "h", "beta"), ("aperiodic", "cchh", "sd")):
        v = {"call": call, "repeat_unit": None, "repeat_unit_seen": unit}
        assert pr.product_class(515.0, v) == cls, (call, unit)


def test_committed_an_unconverted_run_is_none_whatever_its_unit():
    stk, products, arms = EXPECTED["stacking"], EXPECTED["products"], EXPECTED["arms"]
    for arm, unit in (("path_hcp_s8", "cchh"), ("path_hcp_s3", "c"), ("path_hcp_s20", "c")):
        assert arms[arm]["conv_ps"] is None, arm
        assert stk[arm]["call"] == "axis-not-close-packed" and stk[arm]["unit"] == unit, arm
        assert products[arm] == "none", arm
    assert [a for a, r in arms.items() if r["conv_ps"] is None] == \
        ["path_hcp_s3", "path_hcp_s8", "path_hcp_s20"]
    for unit in ("h", "c", "cchh", None):
        assert pr.product_class(None, {"call": "ok", "repeat_unit_seen": unit}) == "none"
    # a converted run without a unit is an error, not a class
    for v in ({"call": "no-axis"}, {"call": "aperiodic", "repeat_unit_seen": None}):
        with pytest.raises(ValueError, match="no stacking unit"):
            pr.product_class(90.0, v)
    with pytest.raises(ValueError, match="not an h/c string"):
        pr.product_class(90.0, {"call": "ok", "repeat_unit_seen": "ch?"})


def test_committed_the_two_definitions_differ_on_exactly_two_runs():
    """The a-CNA class at first conversion (older definition) and the product differ on
    halpha_s3 (a-CNA beta, unit chhchhhh: sd) and path_cubic_s4 (a-CNA gamma, unit
    cccccchh: sd), and on no other run."""
    arms, products, stk = EXPECTED["arms"], EXPECTED["products"], EXPECTED["stacking"]
    differ = [a for a in products if arms[a]["c_product"] != products[a]]
    assert differ == ["halpha_s3", "path_cubic_s4"]
    assert EXPECTED["census_acna"]["definitions_differ_on"] == differ
    assert (arms["halpha_s3"]["c_product"], stk["halpha_s3"]["unit"], products["halpha_s3"]) \
        == ("beta", "chhchhhh", "sd")
    assert (arms["path_cubic_s4"]["c_product"], stk["path_cubic_s4"]["unit"],
            products["path_cubic_s4"]) == ("gamma", "cccccchh", "sd")
    a = EXPECTED["census_acna"]
    assert a["label"] == "older product definition (a-CNA fractions), secondary record"
    assert a["label"] == CONFIG["census_acna_label"]
    # the a-CNA tallies are NOT the table: h_alpha at conversion is 17 / 2 / 1
    assert a["at_conversion_by_chord"]["h_alpha"] == {"sd": 17, "beta": 2, "gamma": 1}


def test_committed_published_holds_only_printed_numbers():
    """Every leaf under `published` is a number the manuscript prints (MANUSCRIPT, with
    where), every printed number is there, and each equals its measured counterpart
    through scripts/compare_expected.py --published, exactly."""
    pub = EXPECTED["published"]
    assert pub == CONFIG["published"]
    leaves = _leaves(pub)
    assert leaves == {k: v for k, (v, _where) in MANUSCRIPT.items()}
    assert all(type(v) is int for v in leaves.values())
    assert EXPECTED["tolerance"] == CONFIG["tolerance"] == {"products_by_cv.*": 0,
                                                            "runs_by_cv.*": 0}
    lines, problems = _compare_expected().compare_published(EXPECTED)
    assert problems == [] and len(lines) == len(MANUSCRIPT) == 5
    # nothing of the path-CV runs is published
    assert not any("path" in k or "total" in k for k in leaves)
    # the a-CNA tally sits outside `published`, with its label
    assert "census_acna" not in pub and EXPECTED["census_acna"]["label"]


def test_committed_a_flipped_unit_fails():
    """halpha_s3's unit mutated to h: the tallies are no longer the paper's, and the
    published check says so."""
    stk = copy.deepcopy(EXPECTED["stacking"])
    stk["halpha_s3"]["unit"] = "h"
    verdicts = {a: _verdict(e) for a, e in stk.items()}
    conv = {a: r["conv_ps"] for a, r in EXPECTED["arms"].items()}
    acna = {a: r["c_product"] for a, r in EXPECTED["arms"].items()}
    blocks = pr.blocks(ARMS_BY_CV, conv, verdicts, acna)
    assert blocks["products"]["halpha_s3"] == "beta"
    assert _table(blocks["products"])["h_alpha"] == (17, 2, 1, 0) != MEASURED_TABLE["h_alpha"]
    assert blocks["definitions_differ_on"] == ["path_cubic_s4"]
    bad = dict(EXPECTED, products_by_cv=blocks["products_by_cv"])
    _lines, problems = _compare_expected().compare_published(bad)
    assert len(problems) == 2 and all("products_by_cv.h_alpha." in p for p in problems)
    # and unmutated, the same function gives the committed blocks
    blocks = pr.blocks(ARMS_BY_CV, conv, {a: _verdict(e) for a, e in
                                          EXPECTED["stacking"].items()}, acna)
    for key in ("products", "products_by_cv", "runs_by_cv"):
        assert blocks[key] == EXPECTED[key], key


def test_committed_the_record_is_what_census_record_writes():
    """census.record() turns the committed GNN record's blocks and configs/census.yaml back
    into the committed file, byte for byte."""
    census = load_analysis("es_agi", "census")
    text = (EXP / "expected" / "agi_es380.json").read_text()
    rec = json.loads(text)
    cfg, _spec = census.select_campaign(CONFIG, SPEC)
    pb = {k: rec[k] for k in ("products_by_cv", "runs_by_cv", "products", "stacking")}
    tal = {"census_acna": rec["census_acna"]}
    records = [{"arm": a, **r} for a, r in rec["arms"].items()]
    doc = census.record(cfg, rec, rec.get("cv_export"), pb, tal, records)
    assert json.dumps(doc, indent=2) + "\n" == text
    assert "the manuscript prints no unit string" in rec["units"]["unit"]

