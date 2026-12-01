"""experiments/entropy_agi against the published AgI entropies (the AgI entropy table, tab:agi_entropy).

Most of this runs on a bare clone, because it checks the experiment's declarations
against the golden numbers rather than recomputing them: the configs must force the
m the table used, the phases must match, and the golden file must be internally
consistent. Transcribing a table by hand is exactly where a digit goes missing.

The tests that need the 400 K trajectories (5 GB each, linked under md/agi/results/)
skip without them.

The table itself is not this experiment's: it lives in figures/si/tab_agi_entropy/ with
every other paper figure under figures/, drawn from its committed figdata, and
tests/figures/test_figure_si_entropy_tables.py checks it.
"""
import json
import re
from pathlib import Path

import pytest
import yaml

from entrovamp.spec import SystemSpec

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "entropy_agi"
GOLD = json.loads((EXP / "expected" / "agi_entropy.json").read_text())
PHASES = ("alpha", "cubic", "hcp")

# The crystallographic first shell of the Ag sublattice: 12 in every phase. This is
# what the paper's own note above tab:entropy states, and it now lives in
# system.yaml rather than in three configs.
FIRST_SHELL_CN = {"alpha": 12, "cubic": 12, "hcp": 12}
# What the REPORT must say: the m the spec gives, on every phase. alpha is
# exchangeable, so the sieve routes it to S_atom and S_loc is not evaluated there,
# but the given m is still recorded; the TABLE prints m = 0 in alpha's row.
REPORTED_M = {"alpha": 12, "cubic": 12, "hcp": 12}
TABLE_M = {"alpha": 0, "cubic": 12, "hcp": 12}
# The archived runs' own train+val split, as an EXACT frame count (their run.log
# Splits tables print train 120,000 + val 20,000). Not the fraction 0.7, which
# resolves to 140001 -- one frame more, and the entire reason the recomputed
# sieve_ratio used to miss the archived one by ~1e-6.
DECISION_FRAMES = 140000
K_AG = {"alpha": 5, "cubic": 5, "hcp": 4}


def test_the_golden_file_is_internally_consistent():
    """Halves, totals and both delta rows must agree, or a digit is wrong."""
    p = GOLD["phases"]
    for name, v in p.items():
        assert v["S_config_per_AgI"] / 2 == pytest.approx(v["S_config_per_atom"],
                                                          abs=1e-9), name
        assert v["S_vib"] + v["S_config_per_atom"] == pytest.approx(v["total"],
                                                                    abs=1e-3), name
    t = GOLD["transitions"]
    for other, key in (("hcp", "hcp_to_alpha"), ("cubic", "cubic_to_alpha")):
        assert p["alpha"]["S_config_per_atom"] - p[other]["S_config_per_atom"] == \
            pytest.approx(t[key]["delta_S_config"], abs=1e-9), key
        assert p["alpha"]["S_vib"] - p[other]["S_vib"] == \
            pytest.approx(t[key]["delta_S_vib"], abs=1e-9), key
        assert p["alpha"]["total"] - p[other]["total"] == \
            pytest.approx(t[key]["delta_total"], abs=1e-3), key


def test_both_transitions_agree_with_the_measurement():
    """7.4 +/- 0.5 J/(K mol) is the experimental anchor for the alpha transition."""
    for key, trans in GOLD["transitions"].items():
        lo = trans["experiment"] - trans["experiment_uncertainty"]
        hi = trans["experiment"] + trans["experiment_uncertainty"]
        assert lo <= trans["delta_total"] <= hi, (
            f"{key}: {trans['delta_total']} outside {lo}-{hi}")


@pytest.mark.parametrize("phase", PHASES)
def test_the_spec_gives_the_m_the_table_used_and_the_config_does_not_repeat_it(phase):
    """The convention is SETTLED, not documented: nothing a reader runs mentions m.

    The published value is S_loc at the crystallographic first shell, 12 for the Ag
    sublattice in all three phases. That is a fact about the phase, so it is stated
    once in system.yaml and read by run_entropy; a config that repeats it is one
    more place for it to be wrong, and one more convention a reader has to know
    about before their rerun reproduces the table.
    """
    spec = SystemSpec.from_yaml(EXP / "system.yaml")
    assert spec.first_shell_cn_for(phase, "Ag") == FIRST_SHELL_CN[phase]
    cfg = yaml.safe_load((EXP / "configs" / f"entropy_{phase}.yaml").read_text())
    assert "m" not in cfg, (
        f"{phase}: m belongs in system.yaml's first_shell_cn, not in the config; "
        f"a config-level m silently overrides the spec")
    assert cfg["element"] == "Ag", "K_I = 1, so iodine contributes nothing"
    # alpha's m = 0 in the table is not declared anywhere: the sieve produces it.
    assert TABLE_M[phase] == GOLD["phases"][phase]["m"]


@pytest.mark.parametrize("phase", PHASES)
def test_the_decision_window_is_the_runs_own_split_stated_once_in_the_spec(phase):
    """The decision window is the LEADING part of the trajectory; the report window
    is what remains after dropping the leading start_frac. They overlap, and that is
    fine -- "two windows" means they are defined differently, not that they are
    disjoint. AgI decides on the first 140000 frames and reports on the last 70%. An
    earlier version of this test asserted sieve_frac < start_frac, which encoded the
    false belief that the decision window must be the smaller one.

    It must be THIS campaign's split, not another's: the LPS value flips alpha, which
    sits at sieve_ratio 0.0021 against a 0.003 threshold. And it must be the exact
    count, not a fraction -- see DECISION_FRAMES.
    """
    spec = SystemSpec.from_yaml(EXP / "system.yaml")
    assert spec.decision_frames(phase) == DECISION_FRAMES
    cfg = yaml.safe_load((EXP / "configs" / f"entropy_{phase}.yaml").read_text())
    assert "sieve_frac" not in cfg and "sieve_frames" not in cfg, (
        f"{phase}: the decision window is system-wide; a config key overrides the "
        f"spec, which is for a sensitivity scan and not for the published run")
    # The REPORT window is in the same file now, for the same reason: it is the other
    # half of one protocol and it is per system (this campaign quotes the last 70%,
    # the metal one the last 30% of its frames). Until 2026-09-21 it was the one of
    # the two still copied into every config.
    assert spec.report_window(phase) == {"start_frac": pytest.approx(0.3)}, (
        f"{phase}: 'last70' is this campaign's convention, stated once in the spec")
    assert "start_frac" not in cfg and "skip_frames" not in cfg, (
        f"{phase}: the report window is system-wide; a config key overrides the spec")
    assert cfg["phase"] == phase, (
        f"{phase}: the config must name its own phase, or the CLI cannot look either "
        f"window up")


@pytest.mark.parametrize("phase", PHASES)
def test_the_config_names_the_manifest_checkpoint_for_that_K(phase):
    cfg = yaml.safe_load((EXP / "configs" / f"entropy_{phase}.yaml").read_text())
    assert f"_{phase}_KAg{K_AG[phase]}_I1_lag30" in cfg["run_dir"], (
        f"{phase}: the table's States column is K_Ag={K_AG[phase]}")
    assert GOLD["phases"][phase]["K_Ag"] == K_AG[phase]


#: What a run_dir must LOOK like, checkable without the tree:
#: ``checkpoints/<tree>/<run>_<YYYYMMDD>_<HHMMSS>/encode_cache``. The timestamp
#: suffix is written by the training runner and is part of the directory name; a
#: config that omits it names a path that has never existed. The substring check
#: above passed on exactly such a path for the whole life of this branch, because
#: a substring cannot notice a missing suffix.
RUN_DIR_SHAPE = re.compile(
    r"^checkpoints/checkpoints_\w+/[\w.-]+_\d{8}_\d{6}/encode_cache$")


@pytest.mark.parametrize("phase", PHASES)
def test_the_config_run_dir_is_shaped_like_a_real_encode_cache(phase):
    """Runs on a bare clone: shape only, no filesystem.

    Two things it pins, both of which were wrong as shipped. (1) The timestamp,
    for the reason above. (2) The root: run_dir starts at `checkpoints/`, i.e. it
    is named relative to the SAME data root as system.yaml's `Data/AgI`, so one
    $ENTROVAMP_DATA resolves both. It used to start at `checkpoints_AgI/`, which
    needs a different root from the dumps -- no single value of the variable
    resolved this experiment.
    """
    cfg = yaml.safe_load((EXP / "configs" / f"entropy_{phase}.yaml").read_text())
    run_dir = cfg["run_dir"]
    assert not run_dir.startswith("/"), "no absolute path in a committed config"
    assert RUN_DIR_SHAPE.match(run_dir), (
        f"{phase}: {run_dir!r} does not look like "
        f"checkpoints/<tree>/<run>_<date>_<time>/encode_cache")
    spec_root = Path(SystemSpec.from_yaml(EXP / "system.yaml").data_root)
    assert not spec_root.is_absolute() and spec_root.parts[0] == "Data", (
        "system.yaml's data_root must be named under the same root as run_dir")


def test_every_config_run_dir_exists():
    """Needs the checkpoint tree.

    The shape test above cannot tell a plausible path from a real one; this can.
    Point ENTROVAMP_DATA at the tree holding both Data/ and checkpoints/.
    """
    from entrovamp.paths import resolve
    missing = []
    for phase in PHASES:
        cfg = yaml.safe_load((EXP / "configs" / f"entropy_{phase}.yaml").read_text())
        try:
            if not Path(resolve(cfg["run_dir"])).is_dir():
                missing.append(cfg["run_dir"])
        except Exception as exc:                      # no data root configured
            pytest.skip(f"no data root for the checkpoint tree: {exc}")
    if len(missing) == len(PHASES):
        pytest.skip("checkpoint tree not reachable from this data root")
    assert not missing, f"run_dir(s) do not exist: {missing}"


def test_the_system_yaml_matches_the_phases_that_are_analysed():
    spec = SystemSpec.from_yaml(EXP / "system.yaml")
    assert set(spec.phases) == set(PHASES)
    assert spec.type_map == {1: 47, 2: 53}, (
        "type 1 is Ag; the inverse silently analyses the wrong sublattice")
    for phase in PHASES:
        assert spec.phase(phase).temperature_K == 400


def test_alpha_is_the_only_exchangeable_phase():
    """alpha is superionic, so identity carries no information and the table says
    m = 0 for it.

    This is not a free-floating claim: it is why alpha's S_config equals its
    S_atom, and why the other two need a conditioned estimate at all. Note that
    NOTHING declares it: system.yaml records alpha's physical first shell (12, the
    same as the ordered phases) and the sieve reaches S_atom from the data.
    """
    regimes = {p: GOLD["phases"][p]["regime"] for p in PHASES}
    assert regimes["alpha"] == "exchangeable"
    assert regimes["cubic"] == regimes["hcp"] == "non-exchangeable"
    assert TABLE_M["alpha"] == 0
    assert GOLD["phases"]["alpha"]["S_config_per_AgI"] > \
        GOLD["phases"]["cubic"]["S_config_per_AgI"], (
        "the superionic phase must carry the most configurational entropy")


def _run_name(run_dir: str) -> str:
    """``AgI_persite_hcp_KAg4_I1_lag30_seed42`` from an encode-cache run_dir."""
    return re.sub(r"_\d{8}_\d{6}$", "", Path(run_dir).parent.name)


@pytest.mark.parametrize("phase", PHASES)
def test_each_phase_has_a_train_config_that_names_its_manifest_run(phase):
    """run/02_train.sh trains configs/train_*.yaml; until 2026-11-14 there were none,
    so the AgI checkpoints could not be retrained from this repository. Each phase's
    config must produce the manifest run's name (task, K, lag, seed: what the runner
    puts before the timestamp), read the phase's dump from system.yaml, and split it so
    train + val is the decision window the analysis uses (DECISION_FRAMES)."""
    from entrovamp.train import experiment_name

    cfg = yaml.safe_load((EXP / "configs" / f"train_{phase}.yaml").read_text())
    entropy = yaml.safe_load((EXP / "configs" / f"entropy_{phase}.yaml").read_text())
    name = experiment_name(cfg)
    assert re.sub(r"_\d{8}_\d{6}$", "", name) == _run_name(entropy["run_dir"])

    spec = SystemSpec.from_yaml(EXP / "system.yaml")
    data = cfg["data"]
    assert data["data_root"] == spec.data_root
    assert data["xyz_files"] == list(spec.phase(phase).files)
    assert {int(k): int(v) for k, v in data["type_map"].items()} == \
        {int(k): int(v) for k, v in spec.type_map.items()}
    n = 200001                                    # frames in each AgI dump
    assert int(n * data["train_ratio"]) + int(n * data["val_ratio"]) == DECISION_FRAMES
    assert not Path(cfg["checkpoint_dir"]).is_absolute()


def test_the_train_configs_are_the_archived_runs_own():
    """Needs the checkpoint tree: each train config against the training_config.yaml
    the manifest run wrote, key by key. Only where the run directory lives and how the
    data root is spelled may differ (the archive's is the source's absolute path and
    registry name, `data.system: AgI`)."""
    from entrovamp.paths import resolve
    for phase in PHASES:
        entropy = yaml.safe_load((EXP / "configs" / f"entropy_{phase}.yaml").read_text())
        try:
            archived = Path(resolve(entropy["run_dir"])).parent / "training_config.yaml"
        except Exception as exc:                      # no data root configured
            pytest.skip(f"no data root for the checkpoint tree: {exc}")
        if not archived.is_file():
            pytest.skip(f"{archived} is not there; point ENTROVAMP_DATA at the tree "
                        f"holding checkpoints/")
        old = yaml.safe_load(archived.read_text())
        new = yaml.safe_load((EXP / "configs" / f"train_{phase}.yaml").read_text())
        assert Path(old["data"].pop("data_root")).parts[-2:] == \
            Path(new["data"].pop("data_root")).parts, phase
        assert old["data"].pop("system") == "AgI"
        old["training"].pop("checkpoint_dir")
        new.pop("checkpoint_dir")
        assert new == old, phase


def test_every_step_a_reader_walks_has_a_script():
    """Train, analyse -- and then the question those two leave open.

    `04_diagnose.sh` is the one that answers "are these states usable?". Nothing in
    this repository did, and for this system that is not academic: two of its three
    phases have states holding under 1% of the argmax votes at the published K.
    """
    run = EXP / "run"
    for name in ("02_train.sh", "03_analyze.sh", "04_diagnose.sh"):
        assert (run / name).is_file(), f"run/{name} is missing"


def test_the_diagnose_script_reuses_the_analysis_configs():
    """One config per phase, shared with 03_analyze.sh, so a diagnosis describes
    exactly the analysis beside it -- and it must not write where a figure reads."""
    text = (EXP / "run" / "04_diagnose.sh").read_text()
    assert "configs/entropy_$name.yaml" in text
    assert "diagnose" in text and "figdata" not in text.split("set -euo")[-1], (
        "the executable half of the script must not touch figdata/")


# --- S_vib: computed by run/04_svib.sh from configs/svib_<phase>.yaml -----------------
# The paper's AgI S_vib (Table S8) is the CLASSICAL
# harmonic entropy of ONE Hann window over frames 60000.. of each dump, integrated
# exactly between the frequency points with no low-energy cut. The configs carry that
# recipe; the bare-clone tests check the recipe, and the data-backed one recomputes all
# three from the dumps.

SVIB_RECIPE = {
    "route": "vacf",
    "kind": "classical",
    "quadrature": "exact",
    "skip_frames": 60000,
    "window": "hann",
    "remove_com": True,
    "low_e_cut_eV": 0,
    "on_negative": "drop",
    "mass_amu": {"Ag": 107.8682, "I": 126.90447},
}
#: The MD facts (files, 10 fs, 400 K, the type map) are not in the configs: each names
#: its run of md/agi/results/manifest.yaml, and the driver takes them from there.
SVIB_KEYS = set(SVIB_RECIPE) | {"md_run", "report_weight_below_cut", "out"}
MD_RUN = {"alpha": "agi/alpha_400K", "hcp": "agi/hcp_400K", "cubic": "agi/cubic_400K"}
MD_ROOT = REPO / "md"


def _svib_config(phase):
    return yaml.safe_load((EXP / "configs" / f"svib_{phase}.yaml").read_text())


@pytest.mark.parametrize("phase", PHASES)
def test_the_svib_config_carries_the_papers_recipe(phase):
    cfg = _svib_config(phase)
    assert set(cfg) == SVIB_KEYS, sorted(set(cfg) ^ SVIB_KEYS)
    for key, want in SVIB_RECIPE.items():
        assert cfg[key] == want, (phase, key, cfg[key])
    assert cfg["md_run"] == MD_RUN[phase]
    assert cfg["out"] == f"_reproduce/svib_{phase}.json"


@pytest.mark.parametrize("phase", PHASES)
def test_the_named_md_run_is_the_phases_400K_dump_at_10_fs(phase):
    """Bare clone: the manifest run each config names gives the facts the configs used
    to state (10 fs, 400 K) and the dump system.yaml lists for that phase, with the
    same type map; no t_eq_ps, so the configs' own skip_frames is the window."""
    from entrovamp.data import read_md_run

    run = read_md_run(MD_RUN[phase], md_root=MD_ROOT)
    spec = SystemSpec.from_yaml(EXP / "system.yaml")
    assert run.timestep_fs == 10 == spec.timestep_fs and run.temperature_K == 400
    assert list(run.files) == list(spec.phases[phase].files)
    assert run.has_velocities and run.t_eq_ps is None
    assert {t: {"Ag": 47, "I": 53}[e] for t, e in run.type_map.items()} == spec.type_map


def test_the_pinned_s_vib_is_the_classical_exact_integral_and_matches_the_golden_table():
    assert GOLD["S_vib_kind"] == "classical"
    golden = json.loads((REPO / "tests" / "golden" / "paper_table.json").read_text())
    assert golden["AgI_S_vib_kind"] == "classical"
    for phase in PHASES:
        g, p = golden["AgI_400K"][phase], GOLD["phases"][phase]
        assert g["S_vib"] == p["S_vib"] and g["total"] == pytest.approx(p["total"], abs=1e-9)
        assert g["S_config"] == pytest.approx(p["S_config_per_atom"], abs=1e-9)
    assert {p: GOLD["phases"][p]["S_vib"] for p in PHASES} == {
        "alpha": 69.482, "hcp": 67.041, "cubic": 66.542}


def test_the_svib_configs_reproduce_the_pinned_values_from_the_dumps():
    """Needs the AgI dumps linked under md/agi/results/ (three ~5 GB files; link them
    with `python md/link_results.py`, md/README.md).

    Runs each config through run_svib exactly as `entrovamp svib -c` does (spec from
    the sibling system.yaml, md/ found above the config), with `out` dropped so nothing
    is written. About a minute per phase.
    """
    from entrovamp.data import read_md_run
    from entrovamp.data.md_runs import MdRunMissingLink
    from entrovamp.svib import run_svib

    spec = SystemSpec.from_yaml(EXP / "system.yaml")
    for phase in PHASES:
        try:
            # md/ resolved as run_svib resolves it for this config ($ENTROVAMP_MD
            # first), so the check and the run look at the same tree
            read_md_run(MD_RUN[phase],
                        start=EXP / "configs" / f"svib_{phase}.yaml").paths()
        except MdRunMissingLink as exc:
            pytest.skip(f"the AgI dumps are not linked under md/agi/results/: {exc}")
    for phase in PHASES:
        path = EXP / "configs" / f"svib_{phase}.yaml"
        cfg = {k: v for k, v in _svib_config(phase).items() if k != "out"}
        report = run_svib(cfg, spec=spec, config_path=path)
        got = report["S_J_per_mol_K_of_dos"]
        assert got == pytest.approx(GOLD["phases"][phase]["S_vib"], abs=1e-3), (phase, got)
        assert report["md_run"] == MD_RUN[phase]


# --- Hong-Liu S_config: the committed records ----------------------------------------
# The SI's neighbour-count comparison (section si:agi_entropy, tab:agi_entropy), computed
# outside this repository; expected/agi_hong_liu.json is the record, and these tests hold
# it to the paper's values.

HL = json.loads((EXP / "expected" / "agi_hong_liu.json").read_text())
#: tab:agi_entropy, "Hong--Liu, 300 fs window", and the n = 0-kept values of the text.
HL_PAPER = {"alpha": 3.258, "hcp": 2.738, "cubic": 1.622}
HL_PAPER_WITH_ZERO = {"alpha": 3.56, "hcp": 2.89, "cubic": 1.52}
#: "300 fs S_conf=..." in the research run's log (last70_si_lags_all/scan.log).
HL_RESEARCH_LOG = {"alpha": "3.258", "hcp": "2.738", "cubic": "1.622"}


def test_agi_hong_liu_json_is_the_papers_and_the_research_logs():
    """The pins are the SI's to its printed precision and the research run's to full
    precision, and the full-precision values round to the SI's."""
    assert HL["units"] == "J/(K mol of atoms)" and HL["R_GAS"] == 8.314
    for phase in PHASES:
        p = HL["phases"][phase]
        assert p["S_config"] == HL_PAPER[phase]
        assert p["S_config_with_zero"] == HL_PAPER_WITH_ZERO[phase]
        assert f"{p['S_config_research']:.3f}" == HL_RESEARCH_LOG[phase]
        assert round(p["S_config_full"], 3) == p["S_config"]
        assert abs(p["S_config_full"] - p["S_config_research"]) < 1e-9
        assert round(p["S_config_with_zero_full"], 2) == p["S_config_with_zero"]
        # the 20-window rule changes S_config by less than 0.2 (SI)
        assert abs(p["S_config_rule_full"] - p["S_config_rule_research"]) < 1e-9
        assert abs(p["S_config_rule_full"] - p["S_config_full"]) < \
            HL["rule_sensitivity_bound"]
    # the table's Delta rows, and the text's Delta with n = 0 kept
    ph = HL["phases"]
    assert round(ph["alpha"]["S_config"] - ph["hcp"]["S_config"], 3) == 0.520
    assert round(ph["alpha"]["S_config"] - ph["cubic"]["S_config"], 3) == 1.636
    assert round(ph["alpha"]["S_config_with_zero_full"]
                 - ph["hcp"]["S_config_with_zero_full"], 2) == 0.68
    assert round(ph["alpha"]["S_config_with_zero_full"]
                 - ph["cubic"]["S_config_with_zero_full"], 2) == 2.05

