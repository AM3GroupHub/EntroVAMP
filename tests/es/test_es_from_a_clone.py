"""The enhanced-sampling steps from a clone: no data root, no md/ link, no archive.

The released set is in the repository (data/released/), so `run/01_fetch.sh` of each
experiment checks it against data/released/manifest.json and links the run folders to it; the
deck step writes the decks, uncompared; the export stops with one line, because it
measures q_ref on the joint dataset, which is not released. Each experiment's "From a
clone" table (in the document DOC_OF names) is this file's FROM_A_CLONE.

Bare clone: every step runs in a copy of the tracked files under tmp_path, with every
ENTROVAMP_* variable unset.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
#: the document of each experiment that holds its walkthrough tables (the reference
#: page, which takes the README's detail)
DOC_OF = {"es_agi": "docs/experiments/es_agi.md"}

#: per experiment: the README's "From a clone" rows, (command, verdict), in order
FROM_A_CLONE = {
    "es_agi": [
        ("bash experiments/es_agi/run/01_fetch.sh", "runs"),
        ("ENTROVAMP_SMOKE=1 bash experiments/es_agi/run/02_train.sh", "refuses"),
        ("bash experiments/es_agi/run/03_export.sh", "refuses"),
        ("bash experiments/es_agi/run/04_deck.sh", "runs"),
        ("bash experiments/es_agi/run/07_md.sh halpha_s1 --dry-run", "runs"),
        ("bash experiments/es_agi/run/08_mliap_latent.sh", "refuses"),
    ],
}


def _tracked(*tops: str) -> list[str]:
    return subprocess.run(["git", "ls-files", *tops], cwd=REPO, capture_output=True,
                          text=True, check=True).stdout.split()


def _copy(root: Path) -> Path:
    """The tracked files a step reads, copied (no md/ link, no run folder, no _*/); the
    package too, so that its run root is the copy's checkpoints/."""
    md_top = [r for r in _tracked("md") if r.count("/") == 1]
    for rel in md_top + _tracked("src", "pyproject.toml", "scripts", "data/released",
                                 "md/es", "experiments/es_agi"):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, dst)
    return root


@pytest.fixture(scope="module")
def clone(tmp_path_factory):
    """One copy for the steps that only add to it (links, _*/ folders); rerunning them is
    a no-op."""
    return _copy(tmp_path_factory.mktemp("from_a_clone") / "clone")


@pytest.fixture
def fresh_clone(tmp_path):
    return _copy(tmp_path / "clone")


def _env(clone: Path, **extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("ENTROVAMP_")
           and k not in ("MLIAPPY_PYTHON", "PYTHONHOME", "VIRTUAL_ENV", "CV_DIR", "DECK_DIR",
                         "RUNS_OUT", "ENV_SETUP")}
    env.update(ENTROVAMP_PY=sys.executable, PYTHONPATH=str(clone / "src"),
               CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", **extra)
    return env


def _run(clone: Path, command: str, **extra) -> subprocess.CompletedProcess:
    words = command.split()
    i = words.index("bash")
    assign, script, args = words[:i], words[i + 1], words[i + 2:]
    env = _env(clone, **dict(a.split("=", 1) for a in assign), **extra)
    return subprocess.run([shutil.which("bash"), str(clone / script), *args], cwd=clone,
                          env=env, capture_output=True, text=True, timeout=900)


def _one_line(text: str) -> str:
    lines = text.strip().splitlines()
    assert len(lines) == 1, text
    return lines[0]


@pytest.mark.parametrize("exp, run, n", [("es_agi", "agi_joint_kag14_mh1_380", 7)])
def test_committed_the_fetch_step_links_the_released_set(exp, run, n, clone):
    p = _run(clone, f"bash experiments/{exp}/run/01_fetch.sh")
    assert p.returncode == 0, p.stdout + p.stderr
    line = _one_line(p.stdout)
    assert line.startswith(f"01_fetch: no data root: the {n} released files in "
                           f"data/released/ match data/released/manifest.json (sha256)")
    models = sorted((clone / "checkpoints" / "agi_es" / run / "models").iterdir())
    assert models and all(m.is_symlink() for m in models)
    released = clone / "data" / "released"
    assert all(released in m.resolve().parents for m in models)
    head = clone / "checkpoints" / "agi_es" / "kag14_380_mlp64_s42" / "models" / "head.pt"
    assert released in head.resolve().parents
    again = _run(clone, f"bash experiments/{exp}/run/01_fetch.sh")     # rerun: a no-op
    assert again.returncode == 0 and again.stdout == p.stdout


@pytest.mark.parametrize("exp", sorted(FROM_A_CLONE))
def test_committed_a_changed_released_byte_stops_the_fetch_step(exp, fresh_clone):
    clone = fresh_clone
    rel = next(r for r in _tracked("data/released") if r.endswith("training_config.yaml")
               and ("agi" in r) == (exp == "es_agi"))
    f = clone / rel
    f.write_bytes(f.read_bytes().replace(b"e", b"E", 1))
    p = _run(clone, f"bash experiments/{exp}/run/01_fetch.sh")
    assert p.returncode != 0 and p.stdout == ""
    assert f"FAIL     {rel}: sha256" in p.stderr
    assert not (clone / "checkpoints").exists()


@pytest.mark.parametrize("exp, decks", [
    ("es_agi", ["plumed_agi_mh1_halpha_380.dat", "plumed_agi_mh1_path_hcp_380.dat",
                "plumed_agi_mh1_path_cubic_380.dat"])])
def test_committed_the_deck_step_writes_the_decks_uncompared(exp, decks, clone):
    p = _run(clone, f"bash experiments/{exp}/run/04_deck.sh")
    assert p.returncode == 0, p.stdout + p.stderr
    assert "not compared with the paper's" in _one_line(p.stdout)
    for d in decks:
        text = (clone / "experiments" / exp / "_deck" / d).read_text()
        assert re.search(r"^\S+: METAD ", text, flags=re.M), d


@pytest.mark.parametrize("command, says", [
    ("ENTROVAMP_SMOKE=1 bash experiments/es_agi/run/02_train.sh", "not released"),
    ("bash experiments/es_agi/run/03_export.sh", "measures q_ref and the basin anchors")])
def test_committed_what_cannot_run_from_a_clone_says_why_in_one_line(command, says, clone):
    p = _run(clone, command)
    assert p.returncode == 1 and "Traceback" not in p.stderr
    line = _one_line(p.stderr)
    assert says in line and "not released" in line


#: what a user must provide for a launch: the engine, its Python, the potential
USER_PROVIDES = ("the engine's Python", "ENTROVAMP_POTENTIAL=", "ENTROVAMP_LMP=")


def _fakes(tmp: Path) -> dict:
    """An engine file and a potential file that is not the campaign's (no engine Python)."""
    tmp.mkdir(parents=True, exist_ok=True)
    lmp, pot = tmp / "lmp", tmp / "potential.pt"
    lmp.write_text("#!/bin/sh\nexit 0\n")
    lmp.chmod(0o755)
    pot.write_bytes(b"not a potential\n")
    return {"ENTROVAMP_LMP": str(lmp), "ENTROVAMP_POTENTIAL": str(pot)}


def _refusals(stderr: str) -> list[str]:
    return [ln for ln in stderr.splitlines() if ln.startswith("REFUSE:")]


LAUNCHES = [("es_agi", "halpha_s1", "es380_agi_halpha_s1")]


@pytest.mark.parametrize("exp, arm, folder", LAUNCHES)
def test_committed_a_launch_from_a_clone_refuses_only_what_a_user_provides(exp, arm, folder,
                                                                          clone, tmp_path):
    """01 and 04, then 07 --dry-run with an engine file and a potential file only: every
    input the released set can give (the start configuration, the deck, the CV files) is
    found; the refusals name only the engine's Python and the potential."""
    for step in ("01_fetch", "04_deck"):
        assert _run(clone, f"bash experiments/{exp}/run/{step}.sh").returncode == 0
    p = _run(clone, f"bash experiments/{exp}/run/07_md.sh {arm} --dry-run",
             RUNS_OUT=str(tmp_path / "runs"), **_fakes(tmp_path / "fake"))
    assert p.returncode == 2, p.stdout + p.stderr
    ref = _refusals(p.stderr)
    assert len(ref) == 2 and all(any(w in r for w in USER_PROVIDES) for r in ref), ref
    assert ("no data root: the released set in the repository (data/released/) is the "
            "data root") in p.stderr


@pytest.mark.parametrize("exp, arm, folder", LAUNCHES)
def test_committed_with_an_engine_and_a_potential_the_dry_run_stages_the_released_inputs(
        exp, arm, folder, clone, tmp_path):
    """The same with stand-ins for what a user provides (an engine Python that imports
    lammps and torch, the potential's own sha256): the dry run stages the run folder, and
    its launch.json takes the start configuration and the CV files from data/released/."""
    sys.path.insert(0, str(REPO / "tests"))
    from test_es_launch_static import fake_engine_python
    import hashlib
    import json
    for step in ("01_fetch", "04_deck"):
        assert _run(clone, f"bash experiments/{exp}/run/{step}.sh").returncode == 0
    fakes = _fakes(tmp_path / "fake")
    pot_sha = hashlib.sha256(Path(fakes["ENTROVAMP_POTENTIAL"]).read_bytes()).hexdigest()
    p = _run(clone, f"bash experiments/{exp}/run/07_md.sh {arm} --dry-run",
             RUNS_OUT=str(tmp_path / "runs"), ENTROVAMP_POTENTIAL_SHA256=pot_sha,
             MLIAPPY_PYTHON=str(fake_engine_python(tmp_path / "engine")), **fakes)
    assert p.returncode == 0, p.stdout + p.stderr
    rec = json.loads((tmp_path / "runs" / folder / "launch.json").read_text())
    released = (clone / "data" / "released").resolve()
    cvs = [k for k in rec["inputs"] if k.startswith("cv_")]
    assert cvs and all(released in Path(rec["inputs"][k]["from"]).parents for k in cvs)
    manifest = {f["sha256"] for spec in json.loads(
        (clone / "data" / "released" / "manifest.json").read_text())["experiments"].values()
        for f in spec.get("files", [])}
    assert all(rec["inputs"][k]["sha256"] in manifest for k in cvs)
    deck = next(k for k in rec["inputs"] if k.endswith(".dat"))
    assert (clone / "experiments" / exp / "_deck") in Path(rec["inputs"][deck]["from"]).parents
    if exp == "es_agi":
        start = rec["inputs"]["startfile"]
        assert released in Path(start["from"]).parents and start["sha256"] in manifest


def test_committed_the_latent_route_from_a_clone_refuses_only_what_a_user_provides(clone):
    p = _run(clone, "bash experiments/es_agi/run/08_mliap_latent.sh")
    assert p.returncode == 2
    assert _refusals(p.stderr) == ["REFUSE: ENTROVAMP_POTENTIAL not set (this script's header)"]


def test_committed_with_a_data_root_the_start_configuration_is_not_linked(fresh_clone,
                                                                           tmp_path):
    """On the authors' machine (a data root) the fetch step makes no md/ link of its own."""
    p = _run(fresh_clone, "bash experiments/es_agi/run/01_fetch.sh",
             ENTROVAMP_DATA=str(tmp_path))
    assert p.returncode == 1
    assert not (fresh_clone / "md/es/agi/results/es").exists()


def _from_a_clone_rows(readme: str) -> list[tuple[str, str]]:
    sec = readme[readme.index("## From a clone\n"):]
    sec = sec[:sec.index("\n## ", 5)]
    return [(m.group(1), m.group(2)) for m in
            re.finditer(r"^\| `(.+?)` \| \*\*(.+?)\*\*", sec, flags=re.M)]


@pytest.mark.parametrize("exp", sorted(FROM_A_CLONE))
def test_committed_the_readme_from_a_clone_table_is_what_these_tests_run(exp):
    readme = (REPO / DOC_OF[exp]).read_text()
    assert _from_a_clone_rows(readme) == FROM_A_CLONE[exp]


def test_committed_after_the_fetch_step_the_md_archive_tests_still_skip(fresh_clone):
    """The fetch step's one md/ link (the start configuration) must not un-skip the tests
    that need the archived runs linked: they skip, as registered, and nothing fails."""
    clone = fresh_clone
    for rel in _tracked("tests", "pytest.ini", "md"):
        dst = clone / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(REPO / rel, dst)
    assert _run(clone, "bash experiments/es_agi/run/01_fetch.sh").returncode == 0
    assert (clone / "md/es/agi/results/es/unbiased/agi380_alpha_s1/final2.data").is_symlink()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-rs",
                        "tests/md/test_md_folder.py", "-k",
                        "archive or linked"],         # the copy is not a checkout
                       cwd=clone, env=_env(clone), capture_output=True, text=True,
                       timeout=900)
    failures = [ln for ln in p.stdout.splitlines() if ln.startswith(("FAILED", "ERROR"))]
    assert p.returncode == 0, "\n".join(failures[:40]) or p.stdout[-3000:]
    assert "failed" not in p.stdout and " error" not in p.stdout
    skipped = [ln for ln in p.stdout.splitlines() if ln.startswith("SKIPPED")]
    assert any("md/es/agi/results/ is not linked" in ln for ln in skipped), p.stdout[-2000:]
