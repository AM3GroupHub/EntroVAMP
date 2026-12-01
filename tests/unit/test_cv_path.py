"""entrovamp.cv.path: the path-CV recalibration COMPUTED, and the es_agi path decks fed from it.

The research recalibration (the authors' research code) is arithmetic on the basin
anchors; its record is copied as experiments/es_agi/configs/path_recalibration_380.json.
Here the package computes it (``entrovamp.cv.path.recalibrate``, through ``entrovamp.cli
deck``'s ``kind: path`` route) and:

Bare clone: from the RECORDED anchors (export.yaml ``anchors_recorded``) every number of
both ``path_alpha_*`` blocks is the record's, the two decks are the archived ones token
for token, the SI settings table (figures/si/tab_es) prints the computed h_alpha width, the
tube half-width is an input that moves the walls only, and the MEASURED route (the committed
CPU export's anchors) stays within a stated bound of the recorded one.

Data root (registered skip): the same bound on the anchors of a fresh run of
experiments/es_agi/run/03_export.sh, and the measured route's deck against the decks
the arms ran.
"""
import copy
import importlib.util
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from entrovamp import cli
from entrovamp.constants import KB_EV
from entrovamp.cv.path import recalibrate
from entrovamp.paths import data_root

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
CONFIGS = EXP / "configs"
RECAL = json.loads((CONFIGS / "path_recalibration_380.json").read_text())
EXPORT = yaml.safe_load((CONFIGS / "export.yaml").read_text())
EXPECTED = json.loads((EXP / "expected" / "agi_es380.json").read_text())
#: flavour -> (record block, product phase, tab_es column)
FLAVOURS = {"path_hcp": ("path_alpha_hcp", "hcp", "path_beta"),
            "path_cubic": ("path_alpha_cubic", "cubic", "path_gamma")}
#: The record's k_B (the research script's KB_EV_PER_K); the package's KB_EV is
#: 8.617333262145e-5, 1.68e-11 relative above it.
RECORD_KB = 8.617333262e-5


def _deck_cfg(flavour: str) -> dict:
    return yaml.safe_load((CONFIGS / f"deck_{flavour}.yaml").read_text())


def _calibrate(flavour: str, cfg: dict | None = None):
    """(spec, calibration) the CLI's path route computes for a deck config."""
    cfg = _deck_cfg(flavour) if cfg is None else cfg
    return cli._path_deck(cfg, CONFIGS / f"deck_{flavour}.yaml")


def _record_value(block: dict, key: str):
    """The record's value of a PathCalibration key (the kappas sit in a sub-block)."""
    kc = block["kappa_check_1kT_at_10pct_overshoot"]
    return {"kappa_from_rule": kc["kappa_from_rule"],
            "kappa": kc["kappa_carried_forward"]}.get(key, block.get(key))


def _flat(node, prefix=""):
    """Every number of a calibration, as (dotted path, float)."""
    if isinstance(node, dict):
        for k, v in node.items():
            yield from _flat(v, f"{prefix}.{k}" if prefix else k)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            yield from _flat(v, f"{prefix}[{i}]")
    else:
        yield prefix, float(node)


def _rel(a: float, b: float) -> float:
    return abs(a - b) / abs(b)


def _active(lines) -> str:
    return "\n".join(lines) + "\n"


def _archived_lines():
    """The archived decks' directive lines, transcribed in test_experiment_es_agi.py
    (the fixtures of test_the_cli_writes_the_archived_deck_token_for_token)."""
    from test_experiment_es_agi import ARCHIVED_ACTIVE_LINES
    return ARCHIVED_ACTIVE_LINES


def _decks():
    spec = importlib.util.spec_from_file_location(
        "compare_plumed_decks", REPO / "scripts" / "compare_plumed_decks.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _cli_deck(tmp_path: Path, flavour: str, **override) -> Path:
    """Write a path deck through ``python -m entrovamp.cli deck``, from a copy of the
    config in tmp_path (its relative ``export:`` made absolute)."""
    cfg = dict(_deck_cfg(flavour), out=str(tmp_path / f"{flavour}.dat"), system=None,
               export=str(CONFIGS / "export.yaml"), **override)
    path = tmp_path / f"deck_{flavour}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    res = subprocess.run([sys.executable, "-m", "entrovamp.cli", "deck", "-c", str(path)],
                         capture_output=True, text=True, cwd=tmp_path)
    assert res.returncode == 0, res.stderr
    return tmp_path / f"{flavour}.dat"


# ------------------------------------------------------------------ bare clone
def test_committed_recorded_anchors_reproduce_the_copied_record():
    """Every number of both ``path_alpha_*`` blocks of path_recalibration_380.json, from
    export.yaml's recorded anchors. MEASURED: every one is bit-identical except
    kappa_from_rule, which carries the difference of the two Boltzmann constants: the
    record's k_B T = 0.0327458663956 eV used the research script's k_B = 8.617333262e-5
    eV/K; the package's KB_EV = 8.617333262145e-5 is 1.68e-11 relative above it (an
    absolute 1.45e-16 eV/K), so the deck route's kappa_from_rule is 511.65416243985936
    against the record's 511.6541624312501, 1.68e-11 relative, and every other number
    within rel 1e-12 (in fact equal). With the record's k_B passed instead,
    kappa_from_rule is the record's bit for bit. The carried kappa (rounded to 5 eV)
    is the same either way."""
    for flavour, (key, other, _col) in FLAVOURS.items():
        spec, cal = _calibrate(flavour)
        block = RECAL[key]
        assert set(cal) == {"corner_A_norm", "corner_B_norm", "u", "n", "path_length_norm",
                            "combine_path", "combine_perp", "sigma_path", "kappa_from_rule",
                            "kappa"}
        for k in cal:
            if k == "kappa_from_rule":
                continue
            got, want = dict(_flat(cal[k])), dict(_flat(_record_value(block, k)))
            assert got.keys() == want.keys(), (flavour, k)
            for p in got:
                assert _rel(got[p], want[p]) <= 1e-12, (flavour, k, p, got[p], want[p])
                assert got[p] == want[p], (flavour, k, p)              # bit for bit
        # kappa_from_rule: the k_B ratio away from the record, and the record's own with
        # the record's k_B
        kb_rel = (KB_EV - RECORD_KB) / RECORD_KB
        assert kb_rel == pytest.approx(1.68e-11, rel=0.01)
        rule = _record_value(block, "kappa_from_rule")
        assert _rel(cal["kappa_from_rule"], rule) == pytest.approx(kb_rel, rel=1e-3)
        rec = EXPORT["anchors_recorded"]
        same = recalibrate({ph: {cv: v["mean"] for cv, v in row.items()} for ph, row in rec.items()},
                           {ph: {cv: v["sd"] for cv, v in row.items()} for ph, row in rec.items()},
                           {f"s_{ph}": RECAL["ceilings"][ph] for ph in RECAL["ceilings"]},
                           "alpha", other, "s_alpha", f"s_{other}",
                           spec["walls"]["half_width"], RECAL["T_op_K"], RECORD_KB,
                           overshoot=0.1, kappa_round=5.0)
        assert same["kappa_from_rule"] == rule
        assert RECORD_KB * RECAL["T_op_K"] == RECAL["kB_T_eV"]
        # what the deck is filled with
        assert spec["box"] == [RECAL["ceilings"]["alpha"], RECAL["ceilings"][other]]
        excl = next(v for k, v in block.items() if k.endswith("_exclusion"))
        assert spec["walls"] == {"half_width": excl["tube_half_width"],
                                 "kappa": block["kappa_check_1kT_at_10pct_overshoot"][
                                     "kappa_carried_forward"]}
    # the literals the brief names
    lit = {"path_hcp": (1.0330793590756484, 0.002236064834931264, 511.6541624312501, 510.0),
           "path_cubic": (1.076162042551985, 0.001959950342489612, 270.62699500495864, 270.0)}
    for flavour, (length, sigma, rule, kappa) in lit.items():
        _spec, cal = _calibrate(flavour)
        assert cal["path_length_norm"] == length and cal["sigma_path"] == sigma
        assert cal["kappa_from_rule"] == pytest.approx(rule, rel=2e-11)   # k_B, above
        assert cal["kappa"] == kappa


def test_committed_recorded_anchors_are_the_campaigns():
    """export.yaml's anchors_recorded are the record's anchors_used / sds_used, exactly
    (both transcribe the research agi_mh1_cv_export_380.json at full precision)."""
    rec = EXPORT["anchors_recorded"]
    assert set(rec) == set(RECAL["anchors_used"]) == {"alpha", "cubic", "hcp"}
    for ph, row in rec.items():
        assert set(row) == {"s_alpha", "s_cubic", "s_hcp"}
        for cv, v in row.items():
            assert set(v) == {"mean", "sd"}
            assert v["mean"] == RECAL["anchors_used"][ph][cv], (ph, cv)
            assert v["sd"] == RECAL["sds_used"][ph][cv], (ph, cv)


def test_committed_the_written_decks_are_the_archived_tokens(tmp_path):
    """Both path decks, written by the CLI from the recorded anchors, equal the archived
    decks' directive lines token for token (scripts/compare_plumed_decks.py --exact)."""
    archived = _archived_lines()
    for flavour in FLAVOURS:
        deck = _cli_deck(tmp_path, flavour)
        ref = tmp_path / f"{flavour}.archived.dat"
        ref.write_text(_active(archived[flavour]))
        res = subprocess.run([sys.executable, str(REPO / "scripts" / "compare_plumed_decks.py"),
                              "--exact", str(deck), str(ref)], capture_output=True, text=True)
        assert res.returncode == 0, res.stdout + res.stderr
        assert "token for token" in res.stdout
        assert "kappa_from_rule" in deck.read_text()          # the comment says how


def test_committed_a_path_deck_config_states_no_computed_number():
    """No COMBINE coefficient, parameter, SIGMA, KAPPA or box is copied into the configs,
    and the CLI refuses a config that states one (a copy that could drift)."""
    for flavour in FLAVOURS:
        cfg = _deck_cfg(flavour)
        p = cfg["plumed"]
        assert set(p["path"]) == {"label"} and set(p["perp"]) == {"label"}
        assert set(p["walls"]) == {"half_width"}
        assert "sigma" not in p and "box" not in p
        assert "recalibration" not in cfg and "recalibration_key" not in cfg
        assert cfg["anchors"] == {"source": "recorded"} and cfg["export"] == "export.yaml"
        assert cfg["kappa_rule"] == {"overshoot": 0.1, "round_to": 5.0}
        for keys, value in ((("sigma",), 0.0022361), (("walls", "kappa"), 510.0),
                            (("path", "coefficients"), [0.1, 0.1]),
                            (("perp", "parameters"), [0.0, 0.0])):
            bad = copy.deepcopy(cfg)
            node = bad["plumed"]
            for k in keys[:-1]:
                node = node[k]
            node[keys[-1]] = value
            with pytest.raises(SystemExit, match="computes plumed." + ".".join(keys)):
                _calibrate(flavour, bad)


def test_committed_a_path_deck_missing_an_input_is_refused_by_name(tmp_path):
    """A missing plumed.cvs / walls / temperature is refused by name, neither as a raw
    KeyError ("path recalibration: 'walls'") nor as write_plumed_path's
    traceback."""
    flavour = sorted(FLAVOURS)[0]
    for keys in (("cvs",), ("temperature",), ("walls", "half_width"), ("perp", "label")):
        bad = copy.deepcopy(_deck_cfg(flavour))
        node = bad["plumed"]
        for k in keys[:-1]:
            node = node[k]
        del node[keys[-1]]
        with pytest.raises(SystemExit, match="must state plumed." + ".".join(keys)):
            _calibrate(flavour, bad)
    bad = dict(_deck_cfg(flavour), out=str(tmp_path / "x.dat"),
               export=str(CONFIGS / "export.yaml"))
    bad["kappa_rule"] = {"overshoot": 0.1, "round_to": 1.0e6}   # kappa rounds to 0
    with pytest.raises(SystemExit, match="^deck: .*kappa"):
        cli._deck(bad, CONFIGS / f"deck_{flavour}.yaml")


def test_committed_tab_es_settings_are_the_computed_ones():
    """figures/si/tab_es/figdata/tab_es.json, GNN column: h_alpha's Gaussian width is
    sd(s_alpha | alpha)/3 from the recorded anchors, rounded as the table prints it
    (figures/si/tab_es/draw.py DECIMALS). The table prints no path-CV setting; the path
    CVs' width, |b - a| and kappa computed from the same anchors, and the deck configs'
    half-width, are held exactly to configs/path_recalibration_380.json by
    test_committed_recorded_anchors_reproduce_the_copied_record."""
    spec = importlib.util.spec_from_file_location("figures_tab_es_draw_cv_path",
                                                  REPO / "figures" / "si" / "tab_es" / "draw.py")
    draw = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(draw)
    table = json.loads((REPO / "figures" / "si" / "tab_es" / "figdata" / "tab_es.json").read_text())
    dec = draw.DECIMALS["gaussian_width"]
    sd_alpha = EXPORT["anchors_recorded"]["alpha"]["s_alpha"]["sd"]
    assert f"{sd_alpha / 3:.{dec}f}" == f"{table['gnn']['gaussian_width']['value']:.{dec}f}" \
        == "0.0080"


def test_committed_half_width_is_an_input_not_derived(tmp_path):
    """Changing the tube half-width changes kappa (k_B T/(0.1 delta)^2, rounded to 5 eV)
    and the walls' AT and KAPPA tokens, and nothing else: not the path, not SIGMA, not the
    grid."""
    rec = EXPORT["anchors_recorded"]
    means = {ph: {cv: v["mean"] for cv, v in row.items()} for ph, row in rec.items()}
    sds = {ph: {cv: v["sd"] for cv, v in row.items()} for ph, row in rec.items()}
    ceil = {f"s_{ph}": -math.log(e) for ph, e in EXPORT["eps"].items()}
    a = recalibrate(means, sds, ceil, "alpha", "hcp", "s_alpha", "s_hcp", 0.08, 380, KB_EV,
                    overshoot=0.1, kappa_round=5.0)
    b = recalibrate(means, sds, ceil, "alpha", "hcp", "s_alpha", "s_hcp", 0.05, 380, KB_EV,
                    overshoot=0.1, kappa_round=5.0)
    assert {k for k in a if a[k] != b[k]} == {"kappa_from_rule", "kappa"}
    assert b["kappa_from_rule"] == pytest.approx(a["kappa_from_rule"] * (0.08 / 0.05) ** 2,
                                                 rel=1e-14)
    assert b["kappa"] == 5.0 * round(b["kappa_from_rule"] / 5.0) == 1310.0
    # through the deck: only the two wall lines move
    decks = _decks()
    cfg = _deck_cfg("path_hcp")
    plumed = copy.deepcopy(cfg["plumed"])
    plumed["walls"]["half_width"] = 0.05
    moved = _cli_deck(tmp_path, "path_hcp", plumed=plumed).read_text()
    diffs = decks.token_differences(moved, _active(_archived_lines()["path_hcp"]))
    assert len(diffs) == 2, diffs
    assert "UPPER_WALLS ARG=s_perp AT=+0.05 KAPPA=1310.0" in diffs[0]
    assert "LOWER_WALLS ARG=s_perp AT=-0.05 KAPPA=1310.0" in diffs[1]


#: The bound of the MEASURED route (anchors measured on CPU by run/03_export.sh) against
#: the RECORDED one (the campaign's anchors, measured on a GPU), per group of numbers,
#: as measured on 2026-11-16 (max over both paths, then a margin of ~1.25x):
#:   direction u, n, the COMBINE coefficients, |b - a|   1.1e-7   (bound 1.5e-7)
#:   corners and PARAMETERS (the anchors themselves)     1.0e-6   (bound 1.25e-6)
#:   SIGMA (the alpha basin's sd, projected)             2.4e-6   (bound 3e-6)
#:   kappa_from_rule, kappa (no anchor enters)           0        (exact)
#: CAUSE: the encoder's float32 forward differs between CPU and GPU at ~1e-6 relative
#: per frame; a basin mean over 502 frames moves by up to 1e-6 relative (the hcp basin's
#: s_hcp, mean 0.80: -1.0e-6; every anchor within 5e-6 of its own sd), a basin sd by up
#: to 2.5e-6 relative (alpha's s_hcp). The chord's DIRECTION is a difference of two far
#: corners over a ~1.0 normalised length, so it moves ~20x less (the spec's "about 5e-8
#: relative"); the parameters ARE the alpha anchor and SIGMA is the alpha sd, so they
#: carry the anchors' own deviation.
MEASURED_BOUNDS = (("u", 1.5e-7), ("n", 1.5e-7), ("combine_path.COEFFICIENTS", 1.5e-7),
                   ("combine_perp.COEFFICIENTS", 1.5e-7), ("path_length_norm", 1.5e-7),
                   ("corner_A_norm", 1.25e-6), ("corner_B_norm", 1.25e-6),
                   ("combine_path.PARAMETERS", 1.25e-6), ("combine_perp.PARAMETERS", 1.25e-6),
                   ("sigma_path", 3e-6), ("kappa_from_rule", 0.0), ("kappa", 0.0))
#: The measured route's deck differs from the archived one in ONE token per path deck
#: and line: the 6-decimal PARAMETERS of the alpha anchor's s_hcp, 7.184423243529933
#: (recorded) -> 7.184423537140338 (measured), i.e. 7.184423 -> 7.184424, a 2.9e-7
#: shift that crosses a rounding boundary. Everything else, SIGMA and the grid included,
#: prints the same. The path_cubic deck is token-identical.
MEASURED_TOKEN_DIFFS = {
    "path_hcp": ["PARAMETERS=0.150212,7.184424", "PARAMETERS=0.150212,7.184424"],
    "path_cubic": [],
}


def _measured_deviations(measured: dict, recorded: dict) -> dict[str, float]:
    """The largest relative deviation of each bound group, measured vs recorded route
    (both computed here, with the same k_B)."""
    out = {}
    for group, _bound in MEASURED_BOUNDS:
        top, _, sub = group.partition(".")
        got, want = measured[top], recorded[top]
        if sub:
            got, want = got[sub], want[sub]
        g, w = dict(_flat(got)), dict(_flat(want))
        out[group] = max(_rel(g[p], w[p]) for p in g)
    return out


def _check_measured_route(tmp_path: Path, manifest: Path, archived: dict[str, str]):
    """The measured route through the CLI, for each flavour in ``archived`` (flavour ->
    the archived deck's text): the bounds, and the deck tokens it moves."""
    decks = _decks()
    for flavour, reference in archived.items():
        anchors = {"source": "measured", "manifest": str(manifest)}
        _spec, measured = _calibrate(flavour, dict(_deck_cfg(flavour), anchors=anchors))
        _spec, recorded = _calibrate(flavour)
        dev = _measured_deviations(measured, recorded)
        report = ", ".join(f"{g} {v:.2e}" for g, v in dev.items())
        print(f"{flavour}: measured vs recorded route, max rel deviation: {report}")
        for group, bound in MEASURED_BOUNDS:
            assert dev[group] <= bound, (flavour, group, dev[group], bound)
        deck = _cli_deck(tmp_path, flavour, anchors=anchors).read_text()
        diffs = decks.token_differences(deck, reference)
        assert len(diffs) == len(MEASURED_TOKEN_DIFFS[flavour]), diffs
        for d, token in zip(diffs, MEASURED_TOKEN_DIFFS[flavour]):
            assert "COMBINE" in d and token in d.split("(written)")[0], d


def _manifest_of_committed_anchors(tmp_path: Path) -> Path:
    """A manifest carrying the committed CPU measurement (expected/agi_es380.json
    cv_export, which test_experiment_es_agi pins EXACTLY to a fresh CPU export)."""
    ex = EXPECTED["cv_export"]
    m = tmp_path / "export_manifest.json"
    m.write_text(json.dumps({"anchors": ex["anchors"],
                             "models": {ph: {"eps": e} for ph, e in ex["eps"].items()}}))
    return m


def test_committed_the_measured_route_is_bounded(tmp_path):
    """The route computed from the committed CPU anchors stays within MEASURED_BOUNDS of
    the recorded route, and its decks differ from the archived ones only as
    MEASURED_TOKEN_DIFFS says."""
    archived = {f: _active(_archived_lines()[f]) for f in FLAVOURS}
    _check_measured_route(tmp_path, _manifest_of_committed_anchors(tmp_path), archived)


def test_committed_a_measured_manifest_with_other_eps_is_refused(tmp_path):
    m = json.loads(_manifest_of_committed_anchors(tmp_path).read_text())
    m["models"]["hcp"]["eps"] = 0.001
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps(m))
    cfg = dict(_deck_cfg("path_hcp"), anchors={"source": "measured", "manifest": str(bad)})
    with pytest.raises(SystemExit, match="exported with eps"):
        _calibrate("path_hcp", cfg)


# ------------------------------------------------------------------ data root
MANIFEST = EXP / "_export" / "export_manifest.json"
ARMS = data_root() / "enhanced_sampling" / "AgI_380K" / "biased"
