"""experiments/quickstart: the whole workflow on the bundled slice, actually run.

`run/run_all.sh` is executed as a user would run it -- bash, on CPU, no data root, no
GPU -- on a copy of the experiment in a temp directory, and what it wrote is checked
against `expected/quickstart.json` with the same checker `run/06_check.sh` uses.
It took 65 s on a shared node at a load average of about 50 (2026-11-15); it is not
marked `slow`.

No value is pinned: 182 frames cannot give a physical number, and the README says so
first. What is pinned is that every step runs and writes what it says, and that the
config-free `entrovamp svib` of step 5 and its config twin `configs/svib_hcp.yaml`
agree value for value.
"""
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "quickstart"
TINY_DUMP = REPO / "data" / "tiny" / "hcp-AgI-400K-slice.dump"
STEPS = ("01_train", "02_encode", "03_entropy", "04_diagnose", "05_svib", "06_check")


def _checker():
    spec = importlib.util.spec_from_file_location("qs_check", EXP / "run" /
                                                  "check_expected.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """run_all.sh on a copy of the experiment, with the package this suite imports."""
    import entrovamp

    root = tmp_path_factory.mktemp("qs") / "experiments" / "quickstart"
    shutil.copytree(EXP, root, ignore=shutil.ignore_patterns("_work"))
    env = {k: v for k, v in os.environ.items() if k != "ENTROVAMP_DATA"}
    src = str(Path(entrovamp.__file__).resolve().parents[1])
    env.update(PYTHON=sys.executable, INPUT_DUMP=str(TINY_DUMP),
               PYTHONPATH=src + os.pathsep + env.get("PYTHONPATH", ""))
    proc = subprocess.run(["bash", str(root / "run" / "run_all.sh")], env=env,
                          capture_output=True, text=True, timeout=900)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    return root, proc.stdout


def test_run_all_runs_every_step_and_says_what_each_wrote(ran):
    _root, out = ran
    lines = out.strip().splitlines()
    for step in STEPS:
        tag = step[:2] + " " + step[3:]
        hits = [line for line in lines if line.startswith(tag)]
        assert len(hits) == 1, (step, out)
    assert lines[-1].startswith("done in ")
    assert len(lines) == len(STEPS) + 1, "one line per step, and the total"
    # the trainer's advertisement ("Tip: ... try installing") is not in the step's log
    assert "Tip:" not in (_root / "_work" / "logs" / "01_train.err").read_text()


def test_what_it_wrote_meets_expected(ran):
    root, _ = ran
    assert _checker().check(root) == []


def test_the_run_is_a_run_folder_in_the_documented_layout(ran):
    """The quickstart is the template for a real run, so it builds what
    checkpoints/README.md describes: one folder per model holding models/,
    training_config.yaml, train.log, encode_cache/, entropy/ and diagnose/
    (here under _work/checkpoints/<system>/, linked as _work/run)."""
    root, _ = ran
    run = root / "_work" / "run"
    assert run.is_symlink() and run.resolve().parent.parent == (
        root / "_work" / "checkpoints").resolve()
    for name in ("models", "encode_cache", "entropy", "diagnose"):
        assert (run / name).is_dir(), name
    for name in ("training_config.yaml", "train.log"):
        assert (run / name).is_file(), name
    ckpt = Path((root / "_work" / "best_checkpoint.txt").read_text().strip())
    assert (run / "models" / ckpt.name).is_file()


def test_the_diagnosis_names_its_checkpoint_and_lag_and_reuses_the_entropy(ran):
    """Step 3 writes the entropy into the run folder; step 4 then names the checkpoint
    and the training lag from that folder and REUSES the report instead of computing it
    a second time, which on a real trajectory would double the most expensive step."""
    root, _ = ran
    run = root / "_work" / "run"
    report = json.loads((run / "diagnose" / "diagnosis.json").read_text())
    ckpt = Path((root / "_work" / "best_checkpoint.txt").read_text().strip())
    assert report["checkpoint"]["name"] == ckpt.name
    assert report["markov_by_window"]["training_lag"] == 5
    ent = report["entropy"]
    assert ent["status"] == "reused", ent
    assert Path(ent["path"]).resolve() == (run / "entropy" / "entropy_Ag.json").resolve()
    written = json.loads((run / "entropy" / "entropy_Ag.json").read_text())
    assert ent["S_config"] == written["S_config"]
    log = (run / "diagnose" / "diagnosis.log").read_text()
    assert "checkpoint   : None" not in log and "training lag unknown" not in log


def test_the_diagnosis_draws_its_figures_and_the_readme_and_script_say_so(ran):
    """Step 4 writes the diagnose figures beside its JSON in the run folder's
    diagnose/, and the README and the step's script say where they are."""
    root, _ = ran
    where = root / "_work" / "run" / "diagnose"
    report = json.loads((where / "diagnosis.json").read_text())
    written = report["figures"]["written"]
    for kind in ("per_atom_states", "lag_scan_eigenvalues", "implied_timescales",
                 "state_populations", "ck_test"):
        name = f"{kind}_Ag.png"
        assert name in written, (name, report["figures"])
        assert (where / name).read_bytes()[:4] == b"\x89PNG"
    # what the README and the step's script say, checked against what was written: the
    # pattern each document gives must name the files the run produced
    pattern = "_work/run/diagnose/<figure>_Ag.png"
    for doc in (EXP / "README.md", EXP / "run" / "04_diagnose.sh"):
        assert pattern in doc.read_text(), doc
    for name in written:
        kind = name[:-len("_Ag.png")]
        assert (root / pattern.replace("<figure>", kind)).is_file(), name


def test_the_checker_catches_a_broken_run(ran, tmp_path):
    """The checker is not vacuous: a missing file and a reversed ordering fail it."""
    root, _ = ran
    broken = tmp_path / "quickstart"
    shutil.copytree(root, broken)
    (broken / "_work" / "run" / "diagnose" / "diagnosis.json").unlink()
    svib = broken / "_work" / "svib_hcp.json"
    report = json.loads(svib.read_text())
    report["quantum"]["S_J_per_mol_K_of_dos"] = report["classical"][
        "S_J_per_mol_K_of_dos"] - 1.0
    svib.write_text(json.dumps(report))
    problems = _checker().check(broken)
    assert any("missing _work/run/diagnose/diagnosis.json" in p for p in problems), \
        problems
    assert any("quantum.S_J_per_mol_K_of_dos" in p for p in problems), problems


def test_the_svib_config_twin_agrees_with_the_command(ran, monkeypatch):
    from entrovamp.cli import load_spec
    from entrovamp.svib import run_svib

    root, _ = ran
    monkeypatch.setenv("ENTROVAMP_DATA", str(root / "_work" / "data"))
    cfg_path = root / "configs" / "svib_hcp.yaml"
    cfg = {k: v for k, v in yaml.safe_load(cfg_path.read_text()).items() if k != "out"}
    via_config = run_svib(cfg, spec=load_spec(cfg, cfg_path))
    via_command = json.loads((root / "_work" / "svib_hcp.json").read_text())
    for key in ("S_J_per_mol_K_of_dos", "F_J_per_mol_of_dos", "U_J_per_mol_of_dos",
                "classical", "quantum", "zpe", "kind", "quadrature", "low_e_cut_eV",
                "dE_eV", "n_frames_used", "frame_window", "dos_modes"):
        assert via_config[key] == via_command[key], key
    assert via_config["masses"] == {
        s: {"amu": m["amu"], "source": "default: ase.data.atomic_masses"}
        for s, m in via_command["masses"].items()}
    assert via_command["settings"]["type_map"] == {
        "value": {"1": "Ag", "2": "I"}, "source": "system.yaml"}


def test_the_readme_says_first_that_no_number_is_physical_and_lists_the_lines():
    text = (EXP / "README.md").read_text()
    head = text.split("## ", 1)[0]
    assert "182 frames" in head and "cannot give a physical number" in head
    assert "bash experiments/quickstart/run/run_all.sh" in head
    # the README and the --dry-run note of run/reproduce.sh point at the page's section,
    # which lists the lines
    assert '`docs/experiments/quickstart.md`, "Your own trajectory"' in " ".join(text.split())
    note = (EXP / "run" / "reproduce.sh").read_text()
    assert 'local docs="$REPO/docs/experiments"' in note
    assert '$(rp_show "$docs/quickstart.md"), \\"Your own trajectory\\"' in note
    section = _page_section("## Your own trajectory")
    # every file the list names exists
    for name in ("run/env.sh", "system.yaml", "configs/train.yaml", "configs/encode.yaml",
                 "configs/entropy.yaml", "configs/diagnose.yaml", "run/05_svib.sh",
                 "configs/svib_hcp.yaml"):
        assert f"`{name}`" in section, name
        assert (EXP / name).is_file(), name
    for key in ("INPUT_DUMP=", "timestep_fs:", "type_map:", "first_shell_cn:",
                "sieve_frames:", "num_states_per_element:", "lag:", "element:",
                "lag_min:", "-T 400 --dt-fs 10"):
        assert key in section, key


def test_the_lines_the_readme_lists_are_the_lines_the_files_have():
    """A listed line that no longer exists in its file is a stale instruction."""
    env = (EXP / "run" / "env.sh").read_text()
    assert 'INPUT_DUMP="${INPUT_DUMP:-' in env
    assert "-T 400 --dt-fs 10" in (EXP / "run" / "05_svib.sh").read_text()
    spec = yaml.safe_load((EXP / "system.yaml").read_text())
    for key in ("timestep_fs", "type_map", "sieve_frames", "start_frac"):
        assert key in spec, key
    assert {"temperature_K", "first_shell_cn"} <= set(spec["phases"]["hcp"])
    train = yaml.safe_load((EXP / "configs" / "train.yaml").read_text())
    assert "num_states_per_element" in train["model"] and "lag" in train["data"]
    encode = yaml.safe_load((EXP / "configs" / "encode.yaml").read_text())
    assert encode["data"]["type_map"] == spec["type_map"]
    diagnose = yaml.safe_load((EXP / "configs" / "diagnose.yaml").read_text())
    assert diagnose["lag_scan"]["lag_min"] == train["data"]["lag"]
    for name in ("entropy", "diagnose"):
        cfg = yaml.safe_load((EXP / "configs" / f"{name}.yaml").read_text())
        assert cfg["element"] in train["model"]["num_states_per_element"]
        assert cfg["phase"] in spec["phases"]


# --- your own trajectory: what the eleven lines leave to the scripts ---------------

def _copy(tmp_path):
    root = tmp_path / "experiments" / "mine"
    shutil.copytree(EXP, root, ignore=shutil.ignore_patterns("_work"))
    return root


def test_no_step_script_names_the_bundled_element():
    """With another element in configs/entropy.yaml, 03_entropy.sh used to stop on a
    missing entropy_Ag.json after the entropy was computed: the element is the configs'
    business, never a script command's (comments may name the example)."""
    for script in sorted((EXP / "run").glob("*.sh")):
        commands = [ln for ln in script.read_text().splitlines()
                    if ln.strip() and not ln.lstrip().startswith("#")]
        for ln in commands:
            assert "_Ag" not in ln and "Ag." not in ln, (script.name, ln)
            # nor the folder's name: a copy reports its own _work/
            assert "experiments/quickstart" not in ln, (script.name, ln)


def test_a_relative_input_dump_is_taken_from_where_you_run(tmp_path):
    """01_train.sh links INPUT_DUMP into _work/data: a relative path used to become a
    link relative to _work/data, which points nowhere."""
    root = _copy(tmp_path)
    (tmp_path / "md.dump").write_text("x")
    show = 'source "$1/run/env.sh" && echo "$INPUT_DUMP"'
    env = {**os.environ, "INPUT_DUMP": "md.dump"}
    r = subprocess.run(["bash", "-c", show, "_", str(root)], cwd=tmp_path, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.strip() == str(tmp_path / "md.dump")
    env["INPUT_DUMP"] = "missing.dump"
    r = subprocess.run(["bash", "-c", show, "_", str(root)], cwd=tmp_path, env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "INPUT_DUMP is not a file" in r.stderr and "missing.dump" in r.stderr


def test_run_all_checks_the_input_dump_before_it_wipes_work(tmp_path):
    """run_all.sh used to `rm -rf _work/` first and only then refuse a mistyped
    INPUT_DUMP, so the previous run's model was gone for nothing."""
    root = _copy(tmp_path)
    kept = root / "_work" / "best_checkpoint.txt"
    kept.parent.mkdir()
    kept.write_text("an earlier run")
    env = {**os.environ, "INPUT_DUMP": str(tmp_path / "missing.dump"),
           "PYTHON": sys.executable}
    r = subprocess.run(["bash", str(root / "run" / "run_all.sh")], cwd=tmp_path, env=env,
                       capture_output=True, text=True)
    assert r.returncode != 0
    assert "INPUT_DUMP is not a file" in r.stderr and "missing.dump" in r.stderr
    assert kept.read_text() == "an earlier run"


def test_the_check_step_says_it_skips_a_dump_that_is_not_the_bundled_slice(tmp_path):
    """expected/quickstart.json pins Ag and 182 frames, so on your own dump step 6 used to
    fail a run that had worked. It now says it skipped, and passes."""
    root = _copy(tmp_path)
    mine = tmp_path / "licl.dump"
    mine.write_text("x")
    env = {**os.environ, "INPUT_DUMP": str(mine), "PYTHON": sys.executable}
    r = subprocess.run(["bash", str(root / "run" / "06_check.sh")], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("06 check:    skipped") and "licl.dump" in r.stdout
    # the bundled slice is still checked: with nothing run, the same step fails and says
    # which step to run first
    env["INPUT_DUMP"] = str(TINY_DUMP)
    r = subprocess.run(["bash", str(root / "run" / "06_check.sh")], env=env,
                       capture_output=True, text=True)
    assert r.returncode == 1 and "run/01_train.sh first" in r.stderr, r.stderr


# --- a step run before its predecessor -------------------------------------------------

def _fake_model(root: Path) -> None:
    """What step 1 leaves for the later steps, without training: the run link and
    best_checkpoint.txt naming a checkpoint in its models/."""
    run = root / "_work" / "checkpoints" / "agi" / "fake_run"
    (run / "models").mkdir(parents=True)
    (run / "models" / "best.ckpt").write_text("x")
    (root / "_work" / "run").symlink_to(run)
    (root / "_work" / "best_checkpoint.txt").write_text(str(run / "models" / "best.ckpt"))


def _step(root: Path, step: str, cwd: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "INPUT_DUMP": str(TINY_DUMP), "PYTHON": sys.executable}
    env.pop("ENTROVAMP_DATA", None)
    return subprocess.run(["bash", str(root / "run" / f"{step}.sh")], cwd=cwd, env=env,
                          capture_output=True, text=True, timeout=300)


@pytest.mark.parametrize("step,first,model", [
    ("02_encode", "01_train", False), ("03_entropy", "01_train", False),
    ("04_diagnose", "01_train", False), ("06_check", "01_train", False),
    ("03_entropy", "02_encode", True), ("04_diagnose", "02_encode", True),
    ("06_check", "02_encode", True)])
def test_a_step_before_its_predecessor_says_in_one_line_which_to_run_first(
        tmp_path, step, first, model):
    """Run on an empty _work/ (or after step 1 only), a step refuses in one line naming
    the step to run first, as the caller would type it, not with a raw `cd:` or `cat:`
    error, and exits 1 without running anything."""
    root = _copy(tmp_path)
    if model:
        _fake_model(root)
    r = _step(root, step, cwd=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    assert r.stdout == "", r.stdout
    lines = r.stderr.strip().splitlines()
    assert len(lines) == 1, r.stderr
    assert f"run bash experiments/mine/run/{first}.sh first" in lines[0], lines[0]
    # every path from the caller's folder: the outputs too, not _work/ alone
    assert "(experiments/mine/_work/" in lines[0] and " _work/" not in lines[0], lines[0]
    assert lines[0].startswith(f"{step}: "), lines[0]
    for raw in ("cd:", "cat:", "No such file", "FAILED"):
        assert raw not in r.stderr, r.stderr
    assert not (root / "_work" / "logs" / f"{step}.out").exists()


def test_the_step_to_run_first_is_named_from_the_callers_folder(tmp_path):
    root = _copy(tmp_path)
    r = _step(root, "03_entropy", cwd=root)
    assert "run bash run/01_train.sh first" in r.stderr, r.stderr
    assert "(_work/best_checkpoint.txt, _work/run/;" in r.stderr, r.stderr


def _copy_with_lib(tmp_path):
    """The experiment and the shared library its reproduce.sh sources."""
    root = _copy(tmp_path)
    (tmp_path / "scripts").mkdir()
    shutil.copy2(REPO / "scripts" / "reproduce_lib.sh", tmp_path / "scripts")
    return root


def _reproduce(root: Path, *args, cwd: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "INPUT_DUMP": str(TINY_DUMP), "PYTHON": sys.executable}
    env.pop("ENTROVAMP_DATA", None)
    return subprocess.run(["bash", str(root / "run" / "reproduce.sh"), *args], cwd=cwd,
                          env=env, capture_output=True, text=True, timeout=300)


def test_check_from_a_later_step_lists_the_missing_output_of_an_earlier_one(tmp_path):
    """`reproduce.sh --check --from 03` lists the outputs of steps 1 and 2 it needs as
    missing, and a run of that range stops before any step."""
    root = _copy_with_lib(tmp_path)
    r = _reproduce(root, "--check", "--from", "03", cwd=tmp_path)
    assert r.returncode == 1, r.stdout + r.stderr
    missing = [ln for ln in r.stdout.splitlines() if ln.startswith("missing: ")]
    assert any("step 01_train" in ln and "--from 01_train" in ln for ln in missing), r.stdout
    assert any("step 02_encode" in ln for ln in missing), r.stdout
    assert "every prerequisite is there" not in r.stdout
    # a run of the same range stops before any step
    r = _reproduce(root, "--from", "03", cwd=tmp_path)
    assert r.returncode == 1 and "nothing was run" in r.stderr, r.stdout + r.stderr
    assert "== [" not in r.stdout
    # with step 1 and 2's outputs there, --from 03 has nothing missing
    _fake_model(root)
    cache = root / "_work" / "run" / "encode_cache"
    cache.mkdir()
    (cache / "encode_0.npz").write_text("x")
    r = _reproduce(root, "--check", "--from", "03", cwd=tmp_path)
    assert r.returncode == 0 and "missing: " not in r.stdout, r.stdout
    # the whole route needs nothing a step of it writes
    r = _reproduce(root, "--check", cwd=tmp_path)
    assert r.returncode == 0, r.stdout


def _page_section(heading: str) -> str:
    """The body of a section of the quickstart's reference page, up to the next one."""
    page = (REPO / "docs" / "experiments" / "quickstart.md").read_text()
    return page.split(f"\n{heading}\n", 1)[1].split("\n## ", 1)[0]


def test_the_readme_says_what_m_counts_and_the_names_to_change():
    """The lines to change, what m counts and the names to change are on the page's
    "Your own trajectory"; the README points at it and at the section on K
    and the lag."""
    flat = " ".join(_page_section("## Your own trajectory").split())
    assert "counted among atoms of the SAME element" in flat
    for key in ("checkpoint_dir: _work/checkpoints/agi", "task_name: quickstart_hcp"):
        assert key in flat, key
    flat = " ".join((EXP / "README.md").read_text().split())
    train = (EXP / "configs" / "train.yaml").read_text()
    assert "checkpoint_dir: _work/checkpoints/agi" in train
    assert "task_name: quickstart_hcp" in train
    # where the documents send you for K, the lag and the verdict exists: the README
    # points at the two page sections, and the one on K and the lag names the two files
    assert ("`docs/experiments/quickstart.md`, \"Your own trajectory\" and \"Choosing K and "
            "the lag, and reading the result\"") in flat
    page = (REPO / "docs" / "experiments" / "quickstart.md").read_text()
    assert "\n## Your own trajectory\n" in page
    page = " ".join(page.split("\n## Choosing K and the lag, and reading the result\n", 1)[1]
                    .split("\n## ", 1)[0].split())
    for rel in ("experiments/README.md",
                "experiments/entropy_lps/configs/train_alpha_Li_300K.yaml"):
        assert rel in page and (REPO / rel).is_file(), rel
    assert "\n## `diagnose`\n" in (
        REPO / "experiments" / "README.md").read_text()
