"""experiments/es_agi: declarations on a bare clone, the measurement on the data.

Bare clone: the configs parse, system.yaml states the three-block partition the CVs
are defined by, the joint config carries the fork's CE convention, every bias parameter
of the three decks is the transcribed one (the path decks' numbers are computed from the
recorded anchors and equal the recalibration record's), the written decks' directive
lines ARE the archived ones, and the committed expected/agi_es380.json reproduces the
44-arm fixture row for row.

Data (registered skips in tests/conftest.py): drive the export -> PLUMED chain on the
fixed frame against the committed frame-0 CVs, and the campaign's own CV files on the
same frames.
"""
import csv
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

from _es import load_analysis
from entrovamp.paths import data_root
from entrovamp.spec import SystemSpec

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
EXPECTED = json.loads((EXP / "expected" / "agi_es380.json").read_text())
SPEC = SystemSpec.from_yaml(EXP / "system.yaml")
CONFIGS = {p.stem: yaml.safe_load(p.read_text()) for p in (EXP / "configs").glob("*.yaml")}
RECAL = json.loads((EXP / "configs" / "path_recalibration_380.json").read_text())
CSV = REPO / "tests" / "fixtures" / "agi_es380_products.csv"
CSV44 = REPO / "tests" / "fixtures" / "agi_es380_products_44.csv"
FLAVOURS = ("halpha", "path_hcp", "path_cubic")
CHORD = {"halpha": "h_alpha", "path_hcp": "path alpha->beta",
         "path_cubic": "path alpha->gamma"}
#: the twelve h_alpha replicas s9-s20
NEW_ARMS = [f"halpha_s{n}" for n in range(9, 21)]


def _script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ------------------------------------------------------------------ bare clone
#: The six configs of the GNN campaign's steps; the latent campaign adds exactly the
#: names in STAGE_ADDED, each asserted to exist and parse in its owning test file.
ORIGINAL_CONFIGS = {"joint_cv", "export", "deck_halpha", "deck_path_hcp",
                    "deck_path_cubic", "census"}
STAGE_ADDED = {"export_latent", "deck_halpha_latent", "deck_path_hcp_latent",
               "deck_path_cubic_latent", "mliap_latent"}


def test_every_config_parses_and_the_six_are_there():
    assert ORIGINAL_CONFIGS <= set(CONFIGS)
    assert all(isinstance(c, dict) and c for c in CONFIGS.values())
    assert set(CONFIGS) <= ORIGINAL_CONFIGS | STAGE_ADDED, \
        sorted(set(CONFIGS) - ORIGINAL_CONFIGS - STAGE_ADDED)


def test_the_blocks_are_alpha_cubic_hcp_and_the_partition_is_5_5_4():
    """The runner refuses any other block order against the npz's block_names."""
    assert [b.phase for b in SPEC.blocks] == ["alpha", "cubic", "hcp"]
    assert SPEC.partition_list() == [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12, 13]]
    assert CONFIGS["joint_cv"]["model"]["num_states_per_element"] == {"Ag": 14}
    assert {int(k): v for k, v in SPEC.type_map.items()} == {1: 47, 2: 53}


def test_the_joint_config_is_the_archived_one_with_the_forks_ce():
    c = CONFIGS["joint_cv"]
    assert (c["data"]["lag"], c["data"]["val_frac"], c["data"]["test_frac"]) == (30, 0.1, 0.1)
    assert c["model"]["get"] == {"dim": 64, "n_layers": 4, "num_heads": 16, "num_rbf": 32,
                                 "max_radius": 5.0}
    assert c["model"]["head_hidden_dim"] is None
    t = c["training"]
    assert (t["learning_rate"], t["batch_size"], t["num_epochs"], t["lr_warmup_epochs"],
            t["anneal_epochs"], t["eta_min"], t["weight_decay"], t["seed"],
            t["num_workers"], t["precision"], t["gradient_clip_val"]) == \
        (1.0e-3, 16, 40, 3, 37, 1.0e-6, 0.0, 42, 2, 32, 1.0)
    loss = c["loss"]
    # NOT the package defaults (both / 1e-8): the fork's MultiPhaseLitModule
    assert (loss["lambda_ce"], loss["ce_element"], loss["ce_endpoints"], loss["ce_eps"]) \
        == (1.0, "Ag", "t", 1.0e-30)


def test_the_export_uses_the_archived_eps_and_bakes_the_recorded_q_ref():
    e = CONFIGS["export"]
    assert e["kind"] == "floored_kl" and e["symbol"] == "Ag"
    assert e["references"] == ["alpha", "cubic", "hcp"]
    assert e["eps"] == {"alpha": 0.01, "cubic": 0.003, "hcp": 0.0001}
    assert e["eps"] == RECAL["eps"]
    for ph, eps in e["eps"].items():
        assert -math.log(eps) == RECAL["ceilings"][ph]
    assert e["bake"] == "recorded" and e["device"] == "cpu"
    for ph, q in e["q_ref_recorded"].items():
        assert len(q) == 14 and sum(q) == pytest.approx(1.0, abs=1e-12), ph


def test_the_halpha_sigma_is_the_alpha_basin_sd_over_three():
    """SIGMA = sd(s_alpha | alpha basin)/3 at 7 decimals: from the campaign's anchor and
    from this checkout's own CPU measurement, the same literal."""
    p = CONFIGS["deck_halpha"]["plumed"]
    assert f"{p['sigma']:.7f}" == "0.0079591"
    assert f"{RECAL['sds_used']['alpha']['s_alpha'] / 3:.7f}" == "0.0079591"
    mine = EXPECTED["cv_export"]["anchors"]["alpha"]["s_alpha"]["sd"]
    assert f"{mine / 3:.7f}" == "0.0079591"
    assert (p["pace"], p["biasfactor"], p["temperature"], p["stride"]) == (25, 100, 380, 100)
    assert "height" not in p                              # the k_B T rule: 0.0327
    assert [m["label"] for m in p["monitors"]] == ["s_hcp"]


@pytest.mark.parametrize("flavour, key, other", [("path_hcp", "path_alpha_hcp", "hcp"),
                                                 ("path_cubic", "path_alpha_cubic", "cubic")])
def test_every_path_number_is_the_recalibration_records(flavour, key, other):
    """The path numbers are COMPUTED by the deck route from export.yaml's recorded
    anchors (entrovamp.cv.path.recalibrate; tests/unit/test_cv_path.py holds every number of
    the record); the ones the deck is filled with are the record's, bit for bit."""
    from entrovamp import cli
    cfg = CONFIGS[f"deck_{flavour}"]
    r = RECAL[key]
    assert cfg["kind"] == "path" and cfg["ends"] == ["alpha", other]
    assert cfg["anchors"] == {"source": "recorded"}
    p, _cal = cli._path_deck(cfg, EXP / "configs" / f"deck_{flavour}.yaml")
    assert p["path"]["coefficients"] == r["combine_path"]["COEFFICIENTS"]
    assert p["path"]["parameters"] == r["combine_path"]["PARAMETERS"]
    assert r["combine_perp"]["PARAMETERS"] == r["combine_path"]["PARAMETERS"]
    assert p["perp"]["coefficients"] == r["combine_perp"]["COEFFICIENTS"]
    excl = next(v for k, v in r.items() if k.endswith("_exclusion"))
    assert p["walls"]["half_width"] == excl["tube_half_width"]       # an input
    assert p["walls"]["kappa"] == r["kappa_check_1kT_at_10pct_overshoot"]["kappa_carried_forward"]
    assert p["sigma"] == r["sigma_path"]
    assert p["box"] == [RECAL["ceilings"]["alpha"], RECAL["ceilings"][other]]
    # the path starts at the alpha anchor, which is the campaign's measured one
    assert p["path"]["parameters"] == [RECAL["anchors_used"]["alpha"]["s_alpha"],
                                       RECAL["anchors_used"]["alpha"][f"s_{other}"]]


#: The census literals of the authors' research code, transcribed here with their source
#: lines. The data do not pin
#: them: no arm has a window-mean bcc in (0.5, 0.6], so `alpha_bcc: 0.6` would pass the
#: re-measured census unchanged.
HARVEST_LITERALS = {
    "kT_eV": 0.03275,              # line 10: KT = 0.03275
    "stride_ps": 5.0,              # line 10: STRIDE_PS = 5.0
    "sustain_ps": 20.0,            # line 10: SUSTAIN_PS = 20.0
    "window_ps": 50.0,             # line 10: WINDOW_PS = 50.0
    "agag_ordered_cut": 3.5,       # line 10: CUT = 3.5
    "md_timestep_ps": 0.001,       # lines 20, 26: (s1 - s0) * 1e-3
    "min_sustain_samples": 3,      # line 31: w.sum() >= 3
    "bcc_lost": 0.2,               # line 31: (R[w, 1] < 0.2).all()
    "classify": {"alpha_bcc": 0.5,     # line 12: if bcc > 0.5: return 'alpha'
                 "pure": 0.6,          # lines 13-14: fcc > 0.6 / hcp > 0.6
                 "other_below": 0.2,   # lines 13-14: hcp < 0.2 / fcc < 0.2
                 "sd_sum": 0.6},       # line 15: if fcc + hcp > 0.6: return 'sd'
}


def test_the_census_thresholds_are_the_harvests_literals():
    es = SPEC.extras["es"]
    for key, want in HARVEST_LITERALS.items():
        assert es[key] == want, (key, es[key], want)
        assert type(es[key]) is type(want), key
    # and the functions' own defaults are the same literals
    import inspect
    census = load_analysis("es_agi", "census")
    sig = inspect.signature(census.classify).parameters
    assert {k: sig[k].default for k in HARVEST_LITERALS["classify"]} == \
        HARVEST_LITERALS["classify"]
    fc = inspect.signature(census.first_conversion).parameters
    assert (fc["bcc_lost"].default, fc["min_samples"].default) == (0.2, 3)


#: The directive lines of the decks the arms ran (identical within each flavour),
#: transcribed so a bare clone checks them too; the data-root test diffs the real files.
ARCHIVED_ACTIVE_LINES = {
    "halpha": [
        "UNITS LENGTH=A ENERGY=eV TIME=ps",
        "s_alpha: METATOMIC MODEL=cv_agi_mh1_alpha.pt SPECIES1=1-256 SPECIES2=257-512 SPECIES_TO_TYPES=47,53 DEVICE=cuda",
        "s_hcp:   METATOMIC MODEL=cv_agi_mh1_hcp.pt   SPECIES1=1-256 SPECIES2=257-512 SPECIES_TO_TYPES=47,53 DEVICE=cuda",
        "metad: METAD ARG=s_alpha PACE=25 HEIGHT=0.0327 SIGMA=0.0079591 BIASFACTOR=100 TEMP=380 FILE=HILLS",
        "FLUSH STRIDE=500",
        "PRINT ARG=s_alpha,s_hcp,metad.bias FILE=COLVAR STRIDE=100 FMT=%22.16f",
    ],
    "path_hcp": [
        "UNITS LENGTH=A ENERGY=eV TIME=ps",
        "s_alpha: METATOMIC MODEL=cv_agi_mh1_alpha.pt SPECIES1=1-256 SPECIES2=257-512 SPECIES_TO_TYPES=47,53 DEVICE=cuda",
        "s_hcp:   METATOMIC MODEL=cv_agi_mh1_hcp.pt   SPECIES1=1-256 SPECIES2=257-512 SPECIES_TO_TYPES=47,53 DEVICE=cuda",
        "s_path: COMBINE ARG=s_alpha,s_hcp COEFFICIENTS=0.160985,-0.072864 PARAMETERS=0.150212,7.184423 POWERS=1,1 PERIODIC=NO",
        "s_perp: COMBINE ARG=s_alpha,s_hcp COEFFICIENTS=0.145729,0.080492  PARAMETERS=0.150212,7.184423 POWERS=1,1 PERIODIC=NO",
        "uwall: UPPER_WALLS ARG=s_perp AT=+0.08 KAPPA=510.0 EXP=2 EPS=1 OFFSET=0",
        "lwall: LOWER_WALLS ARG=s_perp AT=-0.08 KAPPA=510.0 EXP=2 EPS=1 OFFSET=0",
        "metad: METAD ARG=s_path PACE=25 HEIGHT=0.0327 SIGMA=0.0022361 BIASFACTOR=100 TEMP=380 GRID_MIN=-0.1800 GRID_MAX=1.2550 GRID_BIN=2000 FILE=HILLS",
        "FLUSH STRIDE=500",
        "PRINT ARG=s_alpha,s_hcp,s_path,s_perp,metad.bias,uwall.bias,lwall.bias FILE=COLVAR STRIDE=100 FMT=%22.16f",
    ],
    "path_cubic": [
        "UNITS LENGTH=A ENERGY=eV TIME=ps",
        "s_alpha: METATOMIC MODEL=cv_agi_mh1_alpha.pt SPECIES1=1-256 SPECIES2=257-512 SPECIES_TO_TYPES=47,53 DEVICE=cuda",
        "s_cubic: METATOMIC MODEL=cv_agi_mh1_cubic.pt SPECIES1=1-256 SPECIES2=257-512 SPECIES_TO_TYPES=47,53 DEVICE=cuda",
        "s_pac: COMBINE ARG=s_alpha,s_cubic COEFFICIENTS=0.173326,-0.103699 PARAMETERS=0.150212,4.049614 POWERS=1,1 PERIODIC=NO",
        "s_pacp: COMBINE ARG=s_alpha,s_cubic COEFFICIENTS=0.130810,0.137403  PARAMETERS=0.150212,4.049614 POWERS=1,1 PERIODIC=NO",
        "uwall: UPPER_WALLS ARG=s_pacp AT=+0.11 KAPPA=270.0 EXP=2 EPS=1 OFFSET=0",
        "lwall: LOWER_WALLS ARG=s_pacp AT=-0.11 KAPPA=270.0 EXP=2 EPS=1 OFFSET=0",
        "metad: METAD ARG=s_pac PACE=25 HEIGHT=0.0327 SIGMA=0.0019600 BIASFACTOR=100 TEMP=380 GRID_MIN=-0.2100 GRID_MAX=1.2050 GRID_BIN=2200 FILE=HILLS",
        "FLUSH STRIDE=500",
        "PRINT ARG=s_alpha,s_cubic,s_pac,s_pacp,metad.bias,uwall.bias,lwall.bias FILE=COLVAR STRIDE=100 FMT=%22.16f",
    ],
}


@pytest.mark.parametrize("flavour", FLAVOURS)
def test_the_cli_writes_the_archived_deck_token_for_token(tmp_path, flavour):
    cfg = dict(CONFIGS[f"deck_{flavour}"], out=str(tmp_path / "deck.dat"), system=None)
    if cfg.get("kind") == "path":            # its export: is relative to the config
        cfg["export"] = str(EXP / "configs" / cfg["export"])
    cfg_path = tmp_path / "deck.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    res = subprocess.run([sys.executable, "-m", "entrovamp.cli", "deck", "-c",
                          str(cfg_path)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    decks = _script("compare_plumed_decks")
    archived = "\n".join(ARCHIVED_ACTIVE_LINES[flavour]) + "\n"
    assert decks.token_differences((tmp_path / "deck.dat").read_text(), archived) == []


def test_a_moved_combine_coefficient_is_caught_token_for_token(tmp_path):
    """MUTATION: the 7th decimal of one COMBINE coefficient moved by one unit rounds to
    the same 6-decimal token -- and one that does NOT round the same must be caught."""
    from entrovamp import cli
    from entrovamp.cv import write_plumed_path
    decks = _script("compare_plumed_decks")
    archived = "\n".join(ARCHIVED_ACTIVE_LINES["path_hcp"]) + "\n"
    spec, _cal = cli._path_deck(CONFIGS["deck_path_hcp"],
                                EXP / "configs" / "deck_path_hcp.yaml")
    spec["path"]["coefficients"][1] += 1e-6                 # -0.072864 -> -0.072863
    text = write_plumed_path(spec, tmp_path / "m.dat").read_text()
    diffs = decks.token_differences(text, archived)
    assert len(diffs) == 1 and "COEFFICIENTS=0.160985,-0.072863" in diffs[0]


def test_committed_published_is_the_papers():
    """`published` holds the paper's h_alpha products by stacking sequence
    (tab:es_products, the row "GNN") and run count (tests/es/test_es_agi_products.py checks
    it holds nothing else), reproduced exactly; no a-CNA tally is among them."""
    assert EXPECTED["published"] == CONFIGS["census"]["published"]
    assert set(EXPECTED["published"]) == {"products_by_cv", "runs_by_cv"}
    assert EXPECTED["published"]["products_by_cv"]["h_alpha"] == \
        {"sd": 18, "beta": 1, "gamma": 1, "none": 0}
    cmp_lines, cmp_problems = _script("compare_expected").compare_published(EXPECTED)
    assert cmp_problems == [] and len(cmp_lines) == 5


def _csv_value(v: str):
    if v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return v


def _rows(path):
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def test_committed_the_arm_list_is_20_20_4():
    """es.arms: 20 h_alpha, 20 path alpha->beta, 4 path alpha->gamma replicas, s1..sN in
    order; each is an md/ run of the committed manifest under census.yaml's route, whose
    deck companion is the deck file system.yaml names for its flavour."""
    from entrovamp.data.md_runs import read_md_run
    arms = SPEC.extras["es"]["arms"]
    assert arms == {"h_alpha": [f"halpha_s{n}" for n in range(1, 21)],
                    "path alpha->beta": [f"path_hcp_s{n}" for n in range(1, 21)],
                    "path alpha->gamma": [f"path_cubic_s{n}" for n in range(1, 5)]}
    cfg = CONFIGS["census"]
    assert (cfg["md_system"], cfg["md_run_prefix"]) == ("es/agi", "gnn_")
    assert "runs_root" not in cfg
    for flavour in FLAVOURS:
        for arm in arms[CHORD[flavour]]:
            run = read_md_run(f"es/agi/gnn_{arm}", md_root=REPO / "md")
            assert len(run.files) == 1 and run.files[0].endswith("/traj.lammpstrj"), arm
            assert {"colvar", "deck"} <= set(run.companions), arm
            assert Path(run.companions["deck"][0]).name == \
                SPEC.extras["es"]["decks"][flavour], arm


NEW_FIRST_CONVERSION_PS = [210, 105, 90, 555, 880, 100, 70, 285, 140, 115, 160, 145]
NEW_BIAS_KT = [108.7, 73.7, 70.5, 176.2, 211.7, 81.6, 65.8, 133.2, 91.1, 98.1, 108.7, 91.0]


def test_committed_every_arm_is_the_fixtures_row_every_column():
    rows = _rows(CSV44)
    assert len(rows) == 44 == len(EXPECTED["arms"])
    assert [r["arm"] for r in rows] == list(EXPECTED["arms"])
    for r in rows:
        got = EXPECTED["arms"][r["arm"]]
        for col, v in r.items():
            if col != "arm":
                assert got[col] == _csv_value(v), (r["arm"], col, got[col], v)
    assert [EXPECTED["arms"][a]["conv_ps"] for a in NEW_ARMS] == NEW_FIRST_CONVERSION_PS
    assert [EXPECTED["arms"][a]["bias_kT"] for a in NEW_ARMS] == NEW_BIAS_KT
    # every arm ran the full nanosecond, sampled every 5 ps
    assert {(r["t_end_ps"], r["n_samples"]) for r in EXPECTED["arms"].values()} == \
        {(1000.0, 201)}


def test_the_arm_list_is_the_fixtures_by_chord():
    by_chord = {}
    for r in _rows(CSV44):
        by_chord.setdefault(r["chord"], []).append(r["arm"])
    assert by_chord == SPEC.extras["es"]["arms"]


#: The two labels, verbatim: the a-CNA class is the OLDER product definition.
ACNA_LABEL = "older product definition (a-CNA fractions), secondary record"


def test_committed_the_acna_tally_is_labelled():
    """No unlabelled a-CNA tally: the 44-arm one is census_acna; there is no bare
    `census` block."""
    assert "census" not in EXPECTED
    a = EXPECTED["census_acna"]
    assert a["label"] == ACNA_LABEL == CONFIGS["census"]["census_acna_label"]
    assert a["by_chord"] == {"h_alpha": 20, "path alpha->beta": 20, "path alpha->gamma": 4}
    # the 44-arm tallies are the per-arm rows counted (the rows are pinned above)
    arms = EXPECTED["arms"]
    conv = [r for r in arms.values() if r["conv_ps"] is not None]
    assert a["converted"] == len(conv)
    assert a["at_conversion"] == dict(sorted(
        {p: sum(1 for r in arms.values() if r["c_product"] == p)
         for p in {r["c_product"] for r in arms.values()}}.items(),
        key=lambda kv: (-kv[1], kv[0])))
    # the 20 h_alpha replicas at first conversion: 17 sd, 2 beta (s3, s20), 1 gamma (s2);
    # a-CNA classes, NOT the paper's product (read from the stacking sequence)
    h = a["at_conversion_by_chord"]["h_alpha"]
    assert h == {"sd": 17, "beta": 2, "gamma": 1}
    assert [x for x in NEW_ARMS + [f"halpha_s{n}" for n in range(1, 9)]
            if arms[x]["c_product"] == "beta"] == ["halpha_s20", "halpha_s3"]


def test_committed_the_per_run_product_columns_are_labelled_as_acna_classes():
    """c_product / e_product stay column-for-column the research CSV's, and the JSON
    says what they are where a reader sees them: the a-CNA class, the older product
    definition, not the paper's product (halpha_s3 reads beta here, sd by stacking)."""
    for block in ("units", "conventions"):
        for col in ("c_product", "e_product"):
            text = EXPECTED[block][col]
            assert "common-neighbour" in text, (block, col)
            assert "older product definition" in text, (block, col)
            assert "`products`, from the stacking sequence" in text, (block, col)
    assert "at first conversion" in EXPECTED["units"]["c_product"]
    assert "end of the run" in EXPECTED["units"]["e_product"]
    conv = EXPECTED["conventions"]["product_at_conversion"]
    assert "older product definition" in conv and "stacking sequence" in conv
    assert EXPECTED["conventions"] == CONFIGS["census"]["conventions"]
    assert EXPECTED["arms"]["halpha_s3"]["c_product"] == "beta"
    assert EXPECTED["products"]["halpha_s3"] == "sd"


def _unlinked_md(tmp_path):
    """md/es/agi/results/manifest.yaml, copied, with no link next to it."""
    md = tmp_path / "md"
    (md / "es" / "agi" / "results").mkdir(parents=True)
    shutil.copy(REPO / "md" / "es" / "agi" / "results" / "manifest.yaml",
                md / "es" / "agi" / "results" / "manifest.yaml")
    return md


def test_committed_an_unlinked_md_tree_gets_one_line_with_the_hint_not_a_traceback(tmp_path):
    """The two readers of the md/ runs on a manifest without links: --check-links lists
    exactly the 47 runs this experiment reads, and the census stops
    with ONE line naming the run and `python md/link_results.py es/agi`."""
    md = _unlinked_md(tmp_path)
    env = {**os.environ, "ENTROVAMP_MD": str(md), "ENTROVAMP_PY": sys.executable}
    hint = "link them: python md/link_results.py es/agi"
    res = subprocess.run([sys.executable, "analysis/census.py", "-c", "configs/census.yaml",
                          "--check-links", "es/agi/alpha_380K_npt", "es/agi/cubic_380K_npt",
                          "es/agi/hcp_380K_npt"], capture_output=True, text=True, cwd=EXP,
                         env=env)
    assert res.returncode == 1 and "Traceback" not in res.stderr
    lines = res.stdout.strip().splitlines()
    assert len(lines) == 48 and lines[-1].startswith("47 of the 47 md/ runs")
    assert hint in lines[-1]
    named = {ln.split()[1].rstrip(":") for ln in lines[:-1]}
    assert named == {f"es/agi/gnn_{a}" for arms in SPEC.extras["es"]["arms"].values()
                     for a in arms} | {f"es/agi/{p}_380K_npt" for p in ("alpha", "cubic", "hcp")}
    assert not any("latent" in ln or "400K" in ln for ln in lines)
    res = subprocess.run([sys.executable, "analysis/census.py", "-c", "configs/census.yaml"],
                         capture_output=True, text=True, cwd=EXP, env=env)
    assert res.returncode == 1 and "Traceback" not in res.stderr
    err = res.stderr.strip().splitlines()
    assert len(err) == 1 and "gnn_halpha_s1" in err[0] and hint in err[0]


def test_the_frame0_cv_layer_is_recorded_both_ways_and_they_are_equal():
    """On CPU the plumed driver and the interpreter give the same bits for all three."""
    ref = EXPECTED["cv_reference"]
    assert set(ref["frame0"]) == {"s_alpha", "s_cubic", "s_hcp"}
    assert ref["frame0"] == ref["frame0_python"]
    # the fixed frame is an equilibrated ALPHA frame: s_alpha in its basin, the others high
    anchors = EXPECTED["cv_export"]["anchors"]["alpha"]
    for label, value in ref["frame0"].items():
        a = anchors[label]
        assert abs(value - a["mean"]) < 3 * a["sd"], (label, value, a)


def test_the_measured_q_ref_and_anchors_are_the_campaigns_within_the_device_gap():
    """Measured on CPU; the campaign measured on a GPU. q_ref within 3e-6 relative (the
    device gap: the same measurement on the A100 agrees to ~3e-9), and every anchor
    within 1e-5 of its own sd of the campaign's (anchors_used / sds_used)."""
    ex = EXPECTED["cv_export"]
    assert ex["device"] == "cpu"
    assert ex["q_ref_baked"] == {"alpha": "recorded", "cubic": "recorded", "hcp": "recorded"}
    rec = CONFIGS["export"]["q_ref_recorded"]
    for ph, q in ex["q_ref_measured"].items():
        got, want = np.asarray(q["q_ref"]), np.asarray(rec[ph])
        dev = float(np.max(np.abs(got - want) / want))
        assert dev == q["q_ref_max_rel_dev"] and dev < 3e-6, (ph, dev)
        assert q["test_slice"] == [76501, 85001] and q["n_frames"] == 2125
        assert q["route"] == ("z_path" if ph == "hcp" else "buffer")
    for ph, row in ex["anchors"].items():
        assert row["n_frames"] == 502 and row["stride"] == 169
        for cv in ("s_alpha", "s_cubic", "s_hcp"):
            want, sd = RECAL["anchors_used"][ph][cv], RECAL["sds_used"][ph][cv]
            assert abs(row[cv]["mean"] - want) < 1e-5 * sd, (ph, cv)


# ------------------------------------------------------------------ archive
ARMS = data_root() / "enhanced_sampling" / "AgI_380K" / "biased"
#: what the archive tests read under the data root (parked ledger line 128: an archived
#: arm alone does not say the training folder, the joint npz and the CV files are there)
_DATA_FILES = (
    ARMS / "es380_agi_path_hcp_s11" / "COLVAR",
    data_root() / "checkpoints/enhanced_sampling/training/agi_joint_kag14_mh1_380"
    / "best-epoch007-loss-6.8509.ckpt",
    data_root() / "enhanced_sampling/AgI_380K/datasets/agi_joint_mh1_380.npz",
    *(data_root() / f"checkpoints/enhanced_sampling/cv/agi380/cv_agi_mh1_{ph}.pt"
      for ph in ("alpha", "cubic", "hcp")))
needs_data = pytest.mark.skipif(not all(p.is_file() for p in _DATA_FILES),
                                reason="needs the data root's AgI 380 K archive (the joint "
                                       "checkpoint and dataset, the CV files and the "
                                       "archived run es380_agi_path_hcp_s11 under "
                                       "$ENTROVAMP_DATA)")


def _md_root():
    from entrovamp.data.md_runs import find_md_root
    return find_md_root(EXP)


def _md_linked() -> bool:
    """md/es/agi/results/ is linked: the last arm of each chord has its dump, colvar and
    deck. (Any other arm missing is then a FAILURE of the test that reads it.)"""
    from entrovamp.data.md_runs import MdRunError, MdRunMissingLink, read_md_run
    try:
        root = _md_root()
        for arms in SPEC.extras["es"]["arms"].values():
            run = read_md_run(f"es/agi/gnn_{arms[-1]}", md_root=root)
            run.paths()
            run.companion("colvar")
            run.companion("deck")
    except (MdRunError, MdRunMissingLink):
        return False
    return True


needs_md = pytest.mark.skipif(not _md_linked(),
                              reason="needs the 44 GNN arms linked under md/es/agi/results/ "
                                     "(python md/link_results.py es/agi)")
@needs_data
@needs_md
def test_the_driver_reproduces_the_committed_frame0_for_all_three_cvs(tmp_path,
                                                                    es_archived_run):
    """The CV check, end to end: export (baking the recorded q_ref) ->
    metatomic -> ONE plumed deck, three COLVAR columns; the campaign's three files on
    the same frames; and the EAGER checkpoint CV, all against the committed frame 0.
    The config's run: is linked from the data root into tmp_path (es_archived_run)."""
    es_archived_run(CONFIGS["export"]["run"])
    plumed = os.environ.get("ENTROVAMP_PLUMED") or shutil.which("plumed") \
        or str(Path(sys.executable).with_name("plumed"))
    assert Path(plumed).is_file(), "no plumed binary: set ENTROVAMP_PLUMED"
    import torch
    from entrovamp import cli
    from entrovamp.cv import build_floored_kl_cv
    # the measurement does not enter a recorded-q_ref export: keep it short here
    cfg = dict(CONFIGS["export"], out_dir=str(tmp_path / "export"), manifest=None,
               q_ref_target_frames=10, anchor_frames=0)
    cli._export_floored_kl(cfg, EXP / "configs" / "export.yaml")
    from entrovamp.data.md_runs import read_md_run
    from entrovamp.es import lammps_frames as lf
    # the fixed frame, read through the md/ run
    dump = read_md_run("es/agi/alpha_380K_npt", md_root=_md_root()).paths()[0]
    offs = lf.dump_index(dump)
    lo, hi = 0, len(offs)
    while lo < hi:
        mid = (lo + hi) // 2
        if lf.read_frame_at(dump, offs[mid])[0] < 250000:
            lo = mid + 1
        else:
            hi = mid
    step, cell, types, coords = lf.read_frame_at(dump, offs[lo])
    assert step == 250000
    frame = tmp_path / "frame.npz"
    np.savez(frame, positions=coords, cell=cell, numbers=np.where(types == 1, 47, 53))
    ref_json = tmp_path / "ref.json"
    ref_json.write_text(json.dumps({"cv_reference": EXPECTED["cv_reference"]}))
    cv_root = data_root() / "checkpoints/enhanced_sampling/cv/agi380"
    cmd = [sys.executable, str(REPO / "scripts" / "check_plumed_export.py"),
           "--structure", str(frame), "--out-dir", str(tmp_path / "check"),
           "--plumed", plumed, "--frames", "3", "--device", "cpu",
           "--expect", str(ref_json), "--expect-key", "cv_reference.frame0.{label}",
           "--expect-python-key", "cv_reference.frame0_python.{label}",
           "--expect-tol", "0", "--compare-tol", "0"]
    for ph in ("alpha", "cubic", "hcp"):
        cmd += ["--cv", f"s_{ph}={tmp_path / 'export' / f'cv_{ph}.torchscript.pt'}",
                "--compare-metatomic", f"s_{ph}={cv_root / f'cv_agi_mh1_{ph}.pt'}"]
    res = subprocess.run(cmd, capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stdout[-4000:] + res.stderr[-2000:]
    for ph in ("alpha", "cubic", "hcp"):
        assert f"driver frame 0 reproduces the committed reference (s_{ph})" in res.stdout
        assert f"the second model agrees with this CV (s_{ph})" in res.stdout
    assert res.stdout.count("max |diff| 0.000e+00 (tol 0, exact)") == 3   # driver, 3 CVs
    # the eager CV, straight from the checkpoint, on the same frame
    from entrovamp.paths import resolve_run
    ckpt = resolve_run(CONFIGS["export"]["run"]) / "models" / CONFIGS["export"]["checkpoint"]
    pos = torch.tensor(coords, dtype=torch.float64)
    box = torch.tensor(cell, dtype=torch.float64)
    for ph in ("alpha", "cubic", "hcp"):
        cv = build_floored_kl_cv(ckpt, symbol="Ag", ref_states=SPEC.phase_partition[ph],
                                 q_ref=CONFIGS["export"]["q_ref_recorded"][ph],
                                 eps=CONFIGS["export"]["eps"][ph])
        with torch.no_grad():
            assert float(cv(pos, box)) == EXPECTED["cv_reference"]["frame0"][f"s_{ph}"], ph


@needs_data
def test_the_cpu_export_measurement_regenerates_cv_export(tmp_path, es_archived_run):
    """q_ref (6375 frames) and the anchors (1506), re-measured on CPU and compared
    EXACTLY with the committed cv_export: q_ref and the anchors are reproducible on CPU
    (the manifest's out_sha256 is not -- TorchScript bytes differ run to run)."""
    from entrovamp import cli
    es_archived_run(CONFIGS["export"]["run"])
    manifest = tmp_path / "m.json"
    cli._export_floored_kl(dict(CONFIGS["export"], out_dir=str(tmp_path / "x"),
                                manifest=str(manifest)), EXP / "configs" / "export.yaml")
    m = json.loads(manifest.read_text())
    ex = EXPECTED["cv_export"]
    assert m["q_ref"] == ex["q_ref_measured"]
    assert m["anchors"] == ex["anchors"]


@needs_data
def test_the_export_refuses_a_label_swapped_system_yaml(tmp_path, es_archived_run):
    """alpha <-> cubic swapped in a scratch system.yaml, against the archived checkpoint
    (which records the fork's state_partition [5, 5, 4]). Every swapped block is still
    one of the checkpoint's classes, so the old membership check exported cv_alpha
    floored on cubic's states with exit 0; the export must refuse it, before any
    measurement."""
    from entrovamp import cli
    es_archived_run(CONFIGS["export"]["run"])
    spec = yaml.safe_load((EXP / "system.yaml").read_text())
    part = spec["phase_partition"]
    part["alpha"], part["cubic"] = part["cubic"], part["alpha"]
    exp = tmp_path / "exp"
    (exp / "configs").mkdir(parents=True)
    (exp / "system.yaml").write_text(yaml.safe_dump(spec))
    cfg = dict(CONFIGS["export"], out_dir=str(tmp_path / "x"), manifest=None,
               q_ref_target_frames=10, anchor_frames=0)
    with pytest.raises(SystemExit, match="trained with classes"):
        cli._export_floored_kl(cfg, exp / "configs" / "export.yaml")
    assert not (tmp_path / "x").exists(), "refused before anything was written"
