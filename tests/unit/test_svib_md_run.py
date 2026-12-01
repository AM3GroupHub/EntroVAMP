"""``md_run``: an svib config names an MD run of ``md/`` instead of repeating its facts.

``md/<system>/results/manifest.yaml`` says what each run is (its ordered chunk files,
the time between saved frames, the type map, the temperature, and for some runs the
equilibration cut ``t_eq_ps``). A config with ``md_run: <system>/<run>`` takes those
from the manifest through the package's own reader (:mod:`entrovamp.data.md_runs`),
and anything the config ALSO states must agree with it: a config may never silently
override an MD fact.

Everything here runs on a bare clone: a synthetic ``md/`` tree in a temp directory,
and the committed manifests read without their (machine-local) links.
"""
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest
import yaml

from entrovamp.data.md_runs import (LINK_HINT, MdRunError, MdRunMissingLink,
                                    find_md_root, read_md_run, skip_frames_after)
from entrovamp.spec import SystemSpec
from entrovamp.svib import run_svib, svib_from_trajectory
from test_svib_driver import _write_dump

REPO = Path(__file__).resolve().parents[2]
MD = REPO / "md"
SYSTEMS = ("agi", "es/agi", "li3ps4")
DT_FS = 10.0
N_FRAMES = 64          # per chunk file written by _write_dump


def _md_manifest():
    """md/manifest.py, loaded by file path as its README says (no entrovamp import)."""
    spec = importlib.util.spec_from_file_location("md_manifest_t22", MD / "manifest.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --- the package's reader and md/manifest.py agree on every committed run -----------

@pytest.mark.parametrize("system", SYSTEMS)
def test_the_reader_and_md_manifest_py_agree_on_every_committed_run(system):
    """Files (order and location), frame spacing, type map, temperature, t_eq_ps,
    n_frames_used, atom count and velocities, for every run of every manifest. Read
    without the links, so this runs on a bare clone."""
    ref = _md_manifest()
    doc = ref.load(ref.results_dir(system, MD) / "manifest.yaml")
    assert doc["runs"]
    for want in doc["runs"]:
        got = read_md_run(f"{system}/{want['name']}", md_root=MD)
        assert got.system == system and got.name == want["name"]
        assert list(got.files) == want["files"]
        assert got.paths(check=False) == [ref.results_dir(system, MD) / f
                                          for f in want["files"]]
        assert got.timestep_fs == want["timestep_fs"]
        assert got.type_map == want["type_map"]
        assert got.temperature_K == want["temperature_K"]
        assert got.t_eq_ps == want.get("t_eq_ps")
        assert got.n_frames_used == want.get("n_frames_used")
        assert got.n_atoms == want["n_atoms"]
        assert got.has_velocities == want["has_velocities"]
        # the time cut: the reader's first kept frame is md/manifest.py's dropped count
        after = ref.frames_after_cut(want)
        if after is not None:
            assert want["n_frames"] - got.skip_frames() == after == want["n_frames_used"]
        if want.get("t_eq_ps") is None:
            assert got.skip_frames() is None


def test_the_reader_and_md_manifest_py_name_the_same_companion_keys():
    """Two copies of the contract's companion keys (md/manifest.py is not imported by the
    package): they must not drift."""
    from entrovamp.data.md_runs import COMPANION_KEYS
    assert COMPANION_KEYS == _md_manifest().COMPANION_KEYS


def test_the_cut_identity():
    """Frames with time strictly greater than t_eq: floor(1000 t_eq / dt) + 1."""
    assert skip_frames_after(0.0, 6) == 1
    assert skip_frames_after(1500.0, 6) == 250001
    assert skip_frames_after(500.0, 6) == 83334
    assert skip_frames_after(350.0, 6) == 58334
    assert skip_frames_after(600.0, 10) == 60001
    for t_eq, dt in ((0.0, 6), (350.0, 6), (12.3, 7)):
        assert skip_frames_after(t_eq, dt) == math.floor(1000 * t_eq / dt) + 1


# --- a synthetic md/ tree ------------------------------------------------------------

def _run(name="hot_100K", files=("hot_100K/c1.dump", "hot_100K/c2.dump"), **over):
    run = {"name": name, "files": list(files), "format": "lammps-dump-text",
           "n_atoms": 4, "type_map": {1: "Al"}, "timestep_fs": DT_FS,
           "temperature_K": 100, "ensemble": "NVT", "n_frames": None,
           "has_velocities": True, "potential": {"name": "toy", "hash": None},
           "produced_by": "the test suite"}
    run.update(over)
    return run


def _md_tree(root: Path, runs=None, write=True) -> Path:
    """root/md/demo/results/{manifest.yaml, <chunk dumps>}; returns root/md.

    Each chunk is _write_dump's 64-frame record with its steps shifted so the chunks
    of one run are consecutive (steps 0..630, 640..1270, ...)."""
    runs = runs if runs is not None else [_run()]
    res = root / "md" / "demo" / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "manifest.yaml").write_text(yaml.safe_dump(
        {"contract": 1, "system": "demo", "runs": runs}, sort_keys=False))
    if write:
        for run in runs:
            for k, rel in enumerate(run["files"]):
                path = res / rel
                path.parent.mkdir(parents=True, exist_ok=True)
                _write_dump(path, n_frames=N_FRAMES, seed=k)
                text = path.read_text().split("\n")
                for i, line in enumerate(text):
                    if line == "ITEM: TIMESTEP":
                        text[i + 1] = str(int(text[i + 1]) + k * N_FRAMES * 10)
                path.write_text("\n".join(text))
    return root / "md"


def _cfg(**over):
    cfg = {"md_run": "demo/hot_100K", "route": "vacf", "mass_amu": 26.9815385,
           "kind": "quantum", "quadrature": "trapezoid", "low_e_cut_eV": 1.0e-12,
           "on_negative": "error"}
    cfg.update(over)
    return cfg


@pytest.fixture
def md(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path / "no_data_root"))
    return _md_tree(tmp_path)


def _explicit(md_root: Path, **over):
    """The config md_run stands for, written out by hand."""
    res = md_root / "demo" / "results"
    cfg = {k: v for k, v in _cfg().items() if k != "md_run"}
    cfg.update(traj_file=[str(res / "hot_100K" / "c1.dump"),
                          str(res / "hot_100K" / "c2.dump")],
               dt_fs=DT_FS, T_K=100, type_map={1: 13})
    cfg.update(over)
    return cfg


def test_md_run_gives_the_same_report_as_the_facts_written_out(md):
    """The manifest supplies files (in order), spacing, temperature and type map; the
    numbers are those of the config that states them, bit for bit."""
    got = run_svib(_cfg(), config_path=md.parent / "configs" / "x.yaml")
    want = run_svib(_explicit(md))
    for key in ("S_J_per_mol_K_of_dos", "F_J_per_mol_of_dos", "U_J_per_mol_of_dos",
                "classical", "quantum", "n_frames", "n_atoms", "frame_window",
                "dt_fs", "T_K", "n_chunks"):
        assert got[key] == want[key], key
    assert got["n_chunks"] == 2 and got["n_frames"] == 2 * N_FRAMES


def test_the_report_records_the_run_its_files_and_what_came_from_the_manifest(md):
    report = run_svib(_cfg(T_K=100), config_path=md.parent / "x.yaml")
    assert report["md_run"] == "demo/hot_100K"
    assert report["md_files"] == ["demo/results/hot_100K/c1.dump",
                                  "demo/results/hot_100K/c2.dump"]
    # traj_file is what the manifest lists, relative to md/<system>/results/
    assert report["traj_file"] == ["hot_100K/c1.dump", "hot_100K/c2.dump"]
    s = report["md_settings"]
    assert s["traj_file"] == s["dt_fs"] == s["type_map"] == "manifest"
    assert s["T_K"] == "config, agrees with the manifest"
    assert "skip_frames" not in s        # the run has no t_eq_ps and none is stated
    # no machine path in the report
    assert str(md) not in json.dumps(report)


def test_a_single_file_run_reports_traj_file_as_one_name(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, [_run(files=["one.dump"])])
    report = run_svib(_cfg(), config_path=md.parent / "x.yaml")
    assert report["traj_file"] == "one.dump"
    assert report["md_files"] == ["demo/results/one.dump"]


def test_md_run_and_traj_file_together_are_refused(md):
    with pytest.raises(SystemExit, match="md_run.*traj_file|traj_file.*md_run"):
        run_svib(_cfg(traj_file="x.dump"), config_path=md.parent / "x.yaml")


@pytest.mark.parametrize("key,value,stated", [
    ("dt_fs", 6, "6"), ("T_K", 300, "300"), ("type_map", {1: 14}, "14")])
def test_a_config_that_contradicts_the_manifest_is_refused_naming_both(md, key, value,
                                                                     stated):
    with pytest.raises(SystemExit) as exc:
        run_svib(_cfg(**{key: value}), config_path=md.parent / "x.yaml")
    msg = str(exc.value)
    assert key in msg and stated in msg and "demo/hot_100K" in msg
    manifest_value = {"dt_fs": "10", "T_K": "100", "type_map": "13"}[key]
    assert manifest_value in msg


def test_facts_the_config_restates_correctly_are_accepted_and_marked(md):
    report = run_svib(_cfg(dt_fs=10, T_K=100.0, type_map={1: "Al"}),
                      config_path=md.parent / "x.yaml")
    for key in ("dt_fs", "T_K", "type_map"):
        assert report["md_settings"][key] == "config, agrees with the manifest"


def test_a_system_yaml_type_map_that_contradicts_the_manifest_is_refused(md, tmp_path):
    spec_path = tmp_path / "system.yaml"
    spec_path.write_text(yaml.safe_dump({"name": "X", "data_root": ".",
                                         "type_map": {1: 14}, "phases": {}}))
    with pytest.raises(SystemExit, match="type_map"):
        run_svib(_cfg(), spec=SystemSpec.from_yaml(spec_path),
                 config_path=md.parent / "x.yaml")


def test_a_system_yaml_timestep_that_contradicts_the_manifest_is_refused(md, tmp_path):
    spec_path = tmp_path / "system.yaml"
    spec_path.write_text(yaml.safe_dump({"name": "X", "data_root": ".",
                                         "timestep_fs": 6, "phases": {}}))
    with pytest.raises(SystemExit, match="timestep_fs"):
        run_svib(_cfg(), spec=SystemSpec.from_yaml(spec_path),
                 config_path=md.parent / "x.yaml")


def test_the_manifest_cut_is_applied_when_the_config_states_no_window(tmp_path,
                                                                     monkeypatch):
    """t_eq_ps = 0.25 ps at 10 fs: frames with time > 250 fs, i.e. from frame 26."""
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, [_run(t_eq_ps=0.25, n_frames=2 * N_FRAMES,
                                  n_frames_used=2 * N_FRAMES - 26)])
    report = run_svib(_cfg(), config_path=md.parent / "x.yaml")
    assert report["frame_window"] == [26, 2 * N_FRAMES]
    assert report["n_frames_used"] == 2 * N_FRAMES - 26
    assert report["md_settings"]["skip_frames"] == "manifest (t_eq_ps = 0.25)"
    want = run_svib(_explicit(md, skip_frames=26))
    assert report["S_J_per_mol_K_of_dos"] == want["S_J_per_mol_K_of_dos"]


def test_a_window_the_config_states_wins_and_the_report_says_so(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, [_run(t_eq_ps=0.25)])
    report = run_svib(_cfg(skip_frames=3), config_path=md.parent / "x.yaml")
    assert report["frame_window"] == [3, 2 * N_FRAMES]
    assert report["md_settings"]["skip_frames"].startswith("config")
    assert "26" in report["md_settings"]["skip_frames"]     # what the manifest gives
    frac = run_svib(_cfg(start_frac=0.5), config_path=md.parent / "x.yaml")
    assert frac["frame_window"] == [N_FRAMES, 2 * N_FRAMES]
    assert frac["md_settings"]["start_frac"].startswith("config")


def test_a_run_without_velocities_is_refused(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, [_run(has_velocities=False)])
    with pytest.raises(SystemExit, match="velocit"):
        run_svib(_cfg(), config_path=md.parent / "x.yaml")


def test_a_missing_link_says_how_to_link(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, write=False)
    with pytest.raises(SystemExit, match=r"python md/link_results\.py"):
        run_svib(_cfg(), config_path=md.parent / "x.yaml")
    # the reader alone says the same, through a FileNotFoundError
    with pytest.raises(FileNotFoundError, match=r"python md/link_results\.py"):
        read_md_run("demo/hot_100K", md_root=md).paths()


def test_a_dangling_link_says_how_to_link(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, [_run(files=["one.dump"])], write=False)
    (md / "demo" / "results" / "one.dump").symlink_to(tmp_path / "gone.dump")
    with pytest.raises(FileNotFoundError, match=r"dangling.*python md/link_results\.py"):
        read_md_run("demo/hot_100K", md_root=md).paths()


@pytest.mark.parametrize("bad", ["demo", "es/demo/x/hot_100K", "/demo/hot_100K", "",
                                 "demo//hot_100K"])
def test_a_malformed_md_run_is_refused(md, bad):
    with pytest.raises(MdRunError, match="<system>/<run>"):
        read_md_run(bad, md_root=md)


def test_a_system_is_one_or_two_folders_deep(tmp_path, monkeypatch):
    """md/es/<name>/ is the system es/<name>: the run is after the last '/', the md/
    folder that holds only such a system is found, and a three-part label whose first
    two parts are no system names the systems there."""
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = tmp_path / "md"
    res = md / "es" / "demo" / "results"
    res.mkdir(parents=True)
    (res / "manifest.yaml").write_text(yaml.safe_dump(
        {"contract": 1, "system": "es/demo", "runs": [_run()]}, sort_keys=False))
    run = read_md_run("es/demo/hot_100K", md_root=md)
    assert (run.system, run.name, run.label) == ("es/demo", "hot_100K", "es/demo/hot_100K")
    assert run.paths(check=False)[0] == md.absolute() / "es" / "demo" / "results" / \
        "hot_100K" / "c1.dump"
    assert run.md_files()[0] == "es/demo/results/hot_100K/c1.dump"
    cfg_dir = tmp_path / "experiments" / "configs"
    cfg_dir.mkdir(parents=True)
    assert find_md_root(cfg_dir / "svib.yaml") == md
    with pytest.raises(MdRunError, match=r"\['es/demo'\]"):
        read_md_run("es/other/hot_100K", md_root=md)


def test_an_unknown_run_or_system_names_what_there_is(md):
    with pytest.raises(MdRunError, match="hot_100K"):
        read_md_run("demo/cold_1K", md_root=md)
    with pytest.raises(MdRunError, match="demo"):
        read_md_run("nosuch/hot_100K", md_root=md)


# --- where md/ is found ---------------------------------------------------------------

def test_md_is_the_nearest_ancestor_of_the_config_that_holds_one(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path)
    deep = tmp_path / "experiments" / "demo" / "configs"
    deep.mkdir(parents=True)
    assert find_md_root(deep / "svib.yaml") == md
    assert find_md_root(deep) == md


def test_entrovamp_md_beats_the_search(tmp_path, monkeypatch):
    md = _md_tree(tmp_path / "elsewhere")
    monkeypatch.setenv("ENTROVAMP_MD", str(md))
    assert find_md_root(tmp_path / "x" / "svib.yaml") == md


def test_no_md_folder_anywhere_is_refused_naming_entrovamp_md(tmp_path, monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    (tmp_path / "a").mkdir()
    with pytest.raises(MdRunError, match="ENTROVAMP_MD"):
        find_md_root(tmp_path / "a" / "svib.yaml")


def test_the_cli_finds_md_beside_the_config_not_the_working_directory(tmp_path,
                                                                    monkeypatch):
    from entrovamp.cli import main

    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    _md_tree(tmp_path / "repo")
    cfg_dir = tmp_path / "repo" / "experiments" / "demo" / "configs"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "svib_hot.yaml").write_text(yaml.safe_dump(
        _cfg(out=str(tmp_path / "svib.json"))))
    elsewhere = tmp_path / "cwd"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    assert main(["svib", "-c", str(cfg_dir / "svib_hot.yaml")]) == 0
    report = json.loads((tmp_path / "svib.json").read_text())
    assert report["md_run"] == "demo/hot_100K" and report["n_chunks"] == 2


# --- the API mirror ---------------------------------------------------------------------

def test_svib_from_trajectory_takes_md_run_and_gives_the_config_paths_numbers(md,
                                                                            monkeypatch):
    monkeypatch.setenv("ENTROVAMP_MD", str(md))
    got = svib_from_trajectory(md_run="demo/hot_100K", masses={"Al": 26.9815385},
                               kind="quantum", quadrature="trapezoid",
                               low_e_cut_eV=1e-12)
    want = run_svib(_cfg(), config_path=md / "x.yaml")
    assert got["S_J_per_mol_K_of_dos"] == want["S_J_per_mol_K_of_dos"]
    assert got["md_run"] == "demo/hot_100K" and got["md_files"] == want["md_files"]
    for key in ("T_K", "dt_fs", "type_map"):
        assert got["settings"][key]["source"] == "manifest"
    with pytest.raises(ValueError, match="md_run"):
        svib_from_trajectory(["x.dump"], md_run="demo/hot_100K")
    with pytest.raises(ValueError, match="T_K|temperature"):
        svib_from_trajectory(md_run="demo/hot_100K", T=300)


# --- the manifest's counts are checked, md/ must hold a manifest ----------------------

def test_frames_used_that_disagree_with_the_manifest_are_an_error(tmp_path, monkeypatch):
    """The cut came from t_eq_ps and the manifest states n_frames_used: a different
    count means the manifest and the files disagree, so the run is refused, naming
    both numbers."""
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, [_run(t_eq_ps=0.25, n_frames_used=999)])
    with pytest.raises(SystemExit) as exc:
        run_svib(_cfg(), config_path=md.parent / "x.yaml")
    msg = str(exc.value)
    assert "999" in msg and str(2 * N_FRAMES - 26) in msg and "n_frames_used" in msg
    # streamed: refused before the read, from the header count
    with pytest.raises(SystemExit, match="999"):
        run_svib(_cfg(segment_frames=16), config_path=md.parent / "x.yaml")


def test_a_stated_window_keeps_the_warning_not_the_error(tmp_path, monkeypatch, caplog):
    import logging

    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, [_run(t_eq_ps=0.25, n_frames_used=999)])
    with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
        report = run_svib(_cfg(skip_frames=3), config_path=md.parent / "x.yaml")
    assert report["n_frames_used"] == 2 * N_FRAMES - 3
    assert any("skip_frames = 3 is used" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("segment_frames", [None, 16], ids=("loaded", "streamed"))
def test_an_atom_count_that_disagrees_with_the_manifest_is_an_error(
        tmp_path, monkeypatch, segment_frames):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path, [_run(n_atoms=5)])
    with pytest.raises(SystemExit) as exc:
        run_svib(_cfg(segment_frames=segment_frames), config_path=md.parent / "x.yaml")
    msg = str(exc.value)
    assert "n_atoms" in msg and "5" in msg and "4 atoms" in msg


def test_an_md_folder_without_a_manifest_is_passed_over(tmp_path, monkeypatch):
    """A stray md/ (no */results/manifest.yaml) nearer the config is not the one."""
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    md = _md_tree(tmp_path)
    (tmp_path / "experiments" / "md").mkdir(parents=True)        # a stray, empty md/
    cfg_dir = tmp_path / "experiments" / "configs"
    cfg_dir.mkdir()
    assert find_md_root(cfg_dir / "svib.yaml") == md


def test_with_no_manifest_anywhere_the_error_says_what_was_looked_for(tmp_path,
                                                                     monkeypatch):
    monkeypatch.delenv("ENTROVAMP_MD", raising=False)
    (tmp_path / "a" / "md").mkdir(parents=True)
    with pytest.raises(MdRunError, match=r"md/\*/results/manifest\.yaml"):
        find_md_root(tmp_path / "a" / "svib.yaml")


def test_the_api_mirror_checks_the_manifests_counts_too(tmp_path, monkeypatch):
    md = _md_tree(tmp_path, [_run(n_atoms=5)])
    monkeypatch.setenv("ENTROVAMP_MD", str(md))
    with pytest.raises(ValueError, match="n_atoms is 5"):
        svib_from_trajectory(md_run="demo/hot_100K", masses={"Al": 26.9815385})
    md2 = _md_tree(tmp_path / "b", [_run(t_eq_ps=0.25, n_frames_used=999)])
    monkeypatch.setenv("ENTROVAMP_MD", str(md2))
    with pytest.raises(ValueError, match="999"):
        svib_from_trajectory(md_run="demo/hot_100K", masses={"Al": 26.9815385})


# --- contract 2: the companion files of a biased run ----------------------------------

COMPANIONS = {"colvar": "biased/COLVAR", "hills": "biased/HILLS",
              "deck": "biased/plumed.dat", "cv_models": ["biased/a.pt", "biased/b.pt"],
              "log": "biased/lmp.log", "start_data": "biased/start.data"}


def _companion_tree(root: Path, link=True) -> Path:
    """A contract-2 ``md/`` with a biased run (every companion) and a plain run; with
    ``link`` the companions exist as files, without it they are absent."""
    runs = [_run("biased", ["biased/traj.dump"], companions=COMPANIONS),
            _run("plain", ["plain.dump"])]
    res = root / "md" / "demo" / "results"
    res.mkdir(parents=True)
    (res / "manifest.yaml").write_text(yaml.safe_dump(
        {"contract": 2, "system": "demo", "runs": runs}, sort_keys=False))
    if link:
        for rels in COMPANIONS.values():
            for rel in (rels if isinstance(rels, list) else [rels]):
                (res / rel).parent.mkdir(parents=True, exist_ok=True)
                (res / rel).write_text("x")
    return root / "md"


def test_the_package_reader_returns_the_same_companions_as_manifest_py(tmp_path):
    ref = _md_manifest()
    md = _companion_tree(tmp_path)
    doc = ref.load(ref.results_dir("demo", md) / "manifest.yaml")
    assert doc["contract"] == 2
    for want in doc["runs"]:
        got = read_md_run(f"demo/{want['name']}", md_root=md)
        assert got.companions == ref.companions_of(want)
        assert all(isinstance(v, tuple) for v in got.companions.values())
        for key in got.companions:
            paths = got.companion(key)
            assert paths == ref.companion_files("demo", want["name"], key, md_root=md)
            assert all(p.is_absolute() and p.is_file() for p in paths)
    biased = read_md_run("demo/biased", md_root=md)
    assert biased.companions["cv_models"] == ("biased/a.pt", "biased/b.pt")
    assert biased.companion("start_data") == [md.absolute() / "demo" / "results"
                                              / "biased" / "start.data"]
    assert read_md_run("demo/plain", md_root=md).companions == {}


def test_the_committed_runs_read_with_the_companions_md_manifest_py_gives():
    ref = _md_manifest()
    for system in SYSTEMS:
        doc = ref.load(ref.results_dir(system, MD) / "manifest.yaml")
        for want in doc["runs"]:
            got = read_md_run(f"{system}/{want['name']}", md_root=MD)
            assert got.companions == ref.companions_of(want)


def test_a_companion_the_contract_or_the_run_lacks_is_an_md_run_error(tmp_path):
    md = _companion_tree(tmp_path)
    with pytest.raises(MdRunError, match="colvars.*colvar"):
        read_md_run("demo/biased", md_root=md).companion("colvars")
    with pytest.raises(MdRunError, match="plain.*hills"):
        read_md_run("demo/plain", md_root=md).companion("hills")


@pytest.mark.parametrize("companions", [
    {"colvars": "COLVAR"}, {"cv_models": "a.pt"}, {"colvar": ["a", "b"]}, ["COLVAR"],
    {"hills": ""},
])
def test_a_malformed_companions_entry_is_refused_by_the_reader(tmp_path, companions):
    res = tmp_path / "md" / "demo" / "results"
    res.mkdir(parents=True)
    (res / "manifest.yaml").write_text(yaml.safe_dump(
        {"contract": 2, "system": "demo",
         "runs": [_run(companions=companions)]}, sort_keys=False))
    with pytest.raises(MdRunError, match="companions"):
        read_md_run("demo/hot_100K", md_root=tmp_path / "md")


def test_a_missing_or_dangling_companion_says_how_to_link(tmp_path):
    md = _companion_tree(tmp_path, link=False)
    run = read_md_run("demo/biased", md_root=md)
    with pytest.raises(MdRunMissingLink, match=r"HILLS") as e:
        run.companion("hills")
    assert LINK_HINT in str(e.value)
    (md / "demo" / "results" / "biased").mkdir()
    (md / "demo" / "results" / "biased" / "COLVAR").symlink_to(tmp_path / "gone")
    with pytest.raises(MdRunMissingLink, match=r"dangling.*gone") as e:
        run.companion("colvar")
    assert LINK_HINT in str(e.value)


def test_an_old_label_names_the_system_that_has_the_run(tmp_path):
    """A label from before the md/es/ layout (agi/<es run>) is refused, and
    the message names the system whose manifest has a run of that name."""
    md = tmp_path / "md"
    for system, runs in (("agi", [_run("hot_400K")]), ("es/agi", [_run("hot_100K")])):
        res = md / system / "results"
        res.mkdir(parents=True)
        (res / "manifest.yaml").write_text(yaml.safe_dump(
            {"contract": 1, "system": system, "runs": runs}, sort_keys=False))
    with pytest.raises(MdRunError, match=r"a run of that name is es/agi/hot_100K"):
        read_md_run("agi/hot_100K", md_root=md)              # the system exists
    with pytest.raises(MdRunError, match=r"a run of that name is es/agi/hot_100K"):
        read_md_run("old/hot_100K", md_root=md)              # the system does not
    with pytest.raises(MdRunError) as e:
        read_md_run("agi/cold_1K", md_root=md)               # nowhere: no hint
    assert "a run of that name" not in str(e.value)
