"""The AgI launch step and the engine recipe, checked without launching the engine.

`experiments/es_agi/run/07_md.sh <family>_s<N>` launches one metadynamics run with the
repository's deck and CV files, on `run/md/es_agi.in` (the campaign's engine input with
three step counts made variables), from the md/ companion `start_data` of
`es/agi/alpha_380K_npt`, on the potential `system.yaml` names by sha256.
`env/build_lammps.sh` is the engine's recipe, transcribed, then run from fresh clones.
Nothing in this file starts LAMMPS: the launch belongs to a later check. What is
pinned here is static, or the script's own checks and staging run in --dry-run mode.

Bare clone (`test_committed_*`): the input's token diff against the campaign's
transcription, the script's syntax and refusals (on a synthetic md/ root, deck, CV
files and potential), the recipe's label and flags, the potential named and not
shipped, the `es.md` block against the input and the committed manifest.
"""
from __future__ import annotations

import difflib
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
SCRIPT = EXP / "run" / "07_md.sh"
LAUNCH_LIB = REPO / "scripts" / "es_launch.sh"
INPUT = EXP / "run" / "md" / "es_agi.in"
CAMPAIGN_INPUT = REPO / "md" / "es" / "agi" / "code" / "biased" / "es_agi.in"
RECIPE = REPO / "env" / "build_lammps.sh"
ENV_DOC = REPO / "docs" / "env_es.md"
SYSTEM = EXP / "system.yaml"
MANIFEST = REPO / "md" / "es" / "agi" / "results" / "manifest.yaml"


def _md() -> dict:
    return yaml.safe_load(SYSTEM.read_text())["es"]["md"]


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _active_tokens(text: str) -> list[tuple[str, ...]]:
    """Each active line of a LAMMPS input as its tokens: comments (a `#` outside
    quotes, to the end of the line) and blank lines dropped."""
    out = []
    for line in text.splitlines():
        quote, cut = None, len(line)
        for i, ch in enumerate(line):
            if quote:
                quote = None if ch == quote else quote
            elif ch in "'\"":
                quote = ch
            elif ch == "#":
                cut = i
                break
        toks = tuple(line[:cut].split())
        if toks:
            out.append(toks)
    return out


# ---------------------------------------------------------------- the engine input

def test_committed_the_input_differs_from_the_campaigns_only_in_three_variables():
    old = _active_tokens(CAMPAIGN_INPUT.read_text())
    new = _active_tokens(INPUT.read_text())
    sm = difflib.SequenceMatcher(a=old, b=new, autojunk=False)
    changed = [(old[i1:i2], new[j1:j2]) for op, i1, i2, j1, j2 in sm.get_opcodes()
               if op != "equal"]
    assert changed == [
        ([("run", "10000")], [("run", "${nthermo}")]),
        ([("dump", "traj", "all", "custom", "100", "traj.lammpstrj",
           "id", "type", "x", "y", "z", "vx", "vy", "vz")],
         [("dump", "traj", "all", "custom", "${dumpstride}", "traj.lammpstrj",
           "id", "type", "x", "y", "z", "vx", "vy", "vz")]),
        ([("run", "1000000")], [("run", "${nsteps}")]),
    ], changed
    # the thermalization run precedes reset_timestep 0 and the bias, as the campaign's
    order = [t[0] if t[0] != "fix" else f"fix {t[1]}" for t in new
             if t[0] in ("run", "reset_timestep", "fix")]
    assert order == ["fix ensth", "run", "reset_timestep", "fix pl", "fix ens", "run"]
    # none of the three has a default in the file: the launcher always passes them
    for var in ("nthermo", "nsteps", "dumpstride"):
        assert not any(t[:2] == ("variable", var) for t in new), var
        assert f'"-var", "{var}"' in SCRIPT.read_text().replace("'", '"'), var


def test_committed_the_token_diff_sees_a_changed_active_line():
    # the checker itself: a fourth change, or a changed number, is not a comment
    text = INPUT.read_text().replace("tri 1.0 1.0 1.0", "tri 1.0 1.0 5.0", 1)
    assert _active_tokens(text) != _active_tokens(INPUT.read_text())
    assert _active_tokens("timestep 0.001  # a comment\n# only a comment\n") == \
        [("timestep", "0.001")]
    assert _active_tokens("print 'a # b'\n") == [("print", "'a", "#", "b'")]


def test_committed_the_md_block_agrees_with_the_input_and_the_manifest():
    md = _md()
    assert md["potential"] == {
        "name": "MACE-MH-1 matpes-r2scan, ML-IAP cuEquivariance fp32",
        "file": "mace-mh-1_matpes_r2scan-mliap_cueq_fp32.pt",
        "sha256": md["potential"]["sha256"]}
    assert md["start"] == {"md_run": "es/agi/alpha_380K_npt", "companion": "start_data"}
    assert md["velocity_seed_offset"] == 95000 and md["temperature_K"] == 380
    lines = INPUT.read_text().splitlines()
    assert "variable        vseed equal 95000+${seed}" in lines
    assert "velocity        all create ${TK} ${vseed} mom yes rot yes dist gaussian" in lines
    # the committed manifest: the start companion exists, and every 380 K run names
    # this potential by this hash
    runs = {r["name"]: r for r in yaml.safe_load(MANIFEST.read_text())["runs"]}
    assert runs["alpha_380K_npt"]["companions"]["start_data"].endswith("/final2.data")
    es_runs = [r for n, r in runs.items() if n.endswith("_380K_npt") or n.startswith("gnn_")]
    assert len(es_runs) == 3 + 44
    for r in es_runs:
        assert r["potential"]["hash"] == "sha256:" + md["potential"]["sha256"], r["name"]
        assert r["potential"]["file"] == md["potential"]["file"], r["name"]


# ---------------------------------------------------------------- the launch script

_PLACEHOLDER: list[str] = []


def _placeholder_data_root() -> str:
    """One empty temporary folder per session, removed at exit."""
    if not _PLACEHOLDER:
        import atexit
        import tempfile
        _PLACEHOLDER.append(tempfile.mkdtemp(prefix="es_launch_data_root_"))
        atexit.register(shutil.rmtree, _PLACEHOLDER[0], True)
    return _PLACEHOLDER[0]


def fake_engine_python(root: Path, importable: bool = True) -> Path:
    """An interpreter standing in for the engine's own: a wrapper of this Python that
    ignores PYTHONHOME (so it starts whatever the launch sets it to) and, if
    ``importable``, finds stub ``lammps`` and ``torch`` modules; otherwise this
    Python's own path, where ``lammps`` is not."""
    stub = root / "stub"
    for mod in ("lammps", "torch"):
        (stub / mod).mkdir(parents=True, exist_ok=True)
        (stub / mod / "__init__.py").write_text("")
    py = root / "bin" / "python"
    py.parent.mkdir(parents=True, exist_ok=True)
    py.write_text("#!/bin/sh\nunset PYTHONHOME\n"
                  + (f"PYTHONPATH='{stub}'; export PYTHONPATH\n" if importable
                     else "unset PYTHONPATH\n")
                  + f"exec '{sys.executable}' \"$@\"\n")
    py.chmod(0o755)
    return py


_FAKE_PY: list[Path] = []


def _session_engine_python() -> str:
    """One importable stand-in per session, the default MLIAPPY_PYTHON of every launch
    below that does not set its own."""
    if not _FAKE_PY:
        import atexit
        import tempfile
        root = Path(tempfile.mkdtemp(prefix="es_launch_engine_py_"))
        atexit.register(shutil.rmtree, root, True)
        _FAKE_PY.append(fake_engine_python(root))
    return str(_FAKE_PY[0])


def _env(**over) -> dict:
    env = {k: v for k, v in os.environ.items()
           if k not in ("ENTROVAMP_LMP", "ENTROVAMP_POTENTIAL", "RUNS_OUT", "ENV_SETUP",
                        "ENTROVAMP_POTENTIAL_SHA256",
                        "CV_DIR", "DECK_DIR", "NTHERMO", "NSTEPS", "DUMP_STRIDE",
                        "ENTROVAMP_MD", "MLIAPPY_PYTHON", "PYTHONHOME", "VIRTUAL_ENV")}
    env["ENTROVAMP_PY"] = sys.executable
    # the engine's Python: a stand-in that imports lammps and torch (the launch
    # refuses before staging otherwise); tests of that check set their own
    env["MLIAPPY_PYTHON"] = _session_engine_python()
    env["PYTHONPATH"] = str(REPO / "src") + (os.pathsep + env["PYTHONPATH"]
                                             if env.get("PYTHONPATH") else "")
    over.pop("archive", None)          # _synthetic's bookkeeping, not a variable
    # ENTROVAMP_DATA is required: the bare clone gets an empty folder of its own (an
    # explicit None still unsets it)
    if "ENTROVAMP_DATA" not in over and not env.get("ENTROVAMP_DATA"):
        env["ENTROVAMP_DATA"] = _placeholder_data_root()
    env.update({k: str(v) for k, v in over.items() if v is not None})
    for k in [k for k, v in over.items() if v is None]:
        env.pop(k, None)
    return env


def _launch(args, env, cwd=REPO):
    return subprocess.run(["bash", str(SCRIPT), *args], env=env, cwd=cwd,
                          capture_output=True, text=True, timeout=300)


def test_committed_the_launch_script_parses_and_refuses_missing_variables(tmp_path):
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)
    out = tmp_path / "runs"
    r = _launch(["halpha_s1", "--dry-run"],
                _env(ENTROVAMP_LMP=None, ENTROVAMP_POTENTIAL=tmp_path / "p.pt",
                     RUNS_OUT=out))
    assert r.returncode != 0
    assert "REFUSE: ENTROVAMP_LMP not set" in r.stderr, r.stderr
    assert "ENTROVAMP_POTENTIAL" not in r.stderr and "RUNS_OUT" not in r.stderr
    assert not out.exists()
    r = _launch([], _env(ENTROVAMP_LMP=None, ENTROVAMP_POTENTIAL=None, RUNS_OUT=None))
    assert r.returncode != 0
    for what in ("no arm", "ENTROVAMP_LMP", "ENTROVAMP_POTENTIAL", "RUNS_OUT"):
        assert what in r.stderr, (what, r.stderr)


def test_committed_with_no_data_root_the_released_set_is_the_data_root(tmp_path):
    # unset or empty: the repository's data/released/ is the data root (a clone), said in
    # one line; the output folder is checked against it, and the dry run goes through
    syn = _synthetic(tmp_path)
    for i, data in enumerate((None, "")):
        out = tmp_path / f"own{i}" / "runs"
        env = _ok_env(syn, RUNS_OUT=out, ENTROVAMP_DATA=data)
        if data == "":
            env["ENTROVAMP_DATA"] = ""
        r = _launch(["halpha_s3", "--dry-run"], env)
        assert r.returncode == 0, (data, r.stderr)
        assert _refusals(r.stderr) == []
        assert ("no data root: the released set in the repository (data/released/) is the "
                "data root; the output folder is checked against it") in r.stderr
        assert (out / "es380_agi_halpha_s3" / "launch.json").is_file()


def _synthetic(tmp_path: Path) -> dict:
    """A md/ root whose alpha_380K_npt has a start_data, a halpha deck loading two CV
    files, CV files under their metatomic names, an 'engine' and a potential that is not the
    campaign's."""
    # the start configuration is a link into an "archive", as md/ links are
    archive = tmp_path / "archive"
    archive.mkdir()
    (archive / "final2.data").write_text("synthetic start\n")
    md = tmp_path / "md"
    res = md / "es" / "agi" / "results"
    (res / "es").mkdir(parents=True)
    (res / "es" / "final2.data").symlink_to(archive / "final2.data")
    (res / "manifest.yaml").write_text(yaml.safe_dump({"contract": 2, "system": "agi", "runs": [{
        "name": "alpha_380K_npt", "files": ["es/traj.lammpstrj"], "n_atoms": 512,
        "type_map": {1: "Ag", 2: "I"}, "timestep_fs": 10, "temperature_K": 380,
        "has_velocities": True, "companions": {"start_data": "es/final2.data"}}]}))
    deck = tmp_path / "deck"
    deck.mkdir()
    (deck / "plumed_agi_mh1_halpha_380.dat").write_text(
        "# MODEL=cv_agi_mh1_cubic.pt in a comment is not loaded\n"
        "s_alpha: METATOMIC MODEL=cv_agi_mh1_alpha.pt DEVICE=cuda\n"
        "s_hcp: METATOMIC MODEL=cv_agi_mh1_hcp.pt DEVICE=cuda\n")
    # CV files: plain files of the user's own (their folder is not protected), and
    # one linked from the archive (its real folder is)
    cv = tmp_path / "cv"
    cv.mkdir()
    for ph in ("alpha", "cubic"):
        (cv / f"cv_s_{ph}_metatomic.pt").write_bytes(f"cv {ph}".encode())
    (archive / "cv_s_hcp_metatomic.pt").write_bytes(b"cv hcp")
    (cv / "cv_s_hcp_metatomic.pt").symlink_to(archive / "cv_s_hcp_metatomic.pt")
    lmp = tmp_path / "lmp"
    lmp.write_text("#!/bin/sh\nexit 0\n")
    lmp.chmod(0o755)
    # the potential's folder is protected: it gets one of its own
    (tmp_path / "potential").mkdir()
    pot = tmp_path / "potential" / "not_the_potential.pt"
    pot.write_bytes(b"not the campaign's export")
    return dict(ENTROVAMP_MD=md, DECK_DIR=deck, CV_DIR=cv, ENTROVAMP_LMP=lmp,
                ENTROVAMP_POTENTIAL=pot, archive=archive)


def _refusals(stderr: str) -> list[str]:
    return [line for line in stderr.splitlines() if line.startswith("REFUSE: ")]


def test_committed_a_wrong_potential_is_the_only_refusal_and_nothing_is_staged(tmp_path):
    syn = _synthetic(tmp_path)
    out = tmp_path / "runs"
    (tmp_path / "dataroot").mkdir()
    r = _launch(["halpha_s3", "--dry-run"],
                _env(**syn, RUNS_OUT=out, ENTROVAMP_DATA=tmp_path / "dataroot"))
    assert r.returncode == 2
    ref = _refusals(r.stderr)
    assert len(ref) == 1 and "ENTROVAMP_POTENTIAL" in ref[0], r.stderr
    assert _md()["potential"]["sha256"] in ref[0]
    # STRICT by default: the refusal names the opt-in, it does not take it
    assert f"ENTROVAMP_POTENTIAL_SHA256={_sha256(syn['ENTROVAMP_POTENTIAL'])}" in ref[0]
    assert not out.exists()


def test_committed_an_own_potential_is_accepted_only_by_its_named_checksum(tmp_path):
    syn = _synthetic(tmp_path)
    own = _sha256(syn["ENTROVAMP_POTENTIAL"])
    out = tmp_path / "runs"
    r = _launch(["halpha_s3", "--dry-run"],
                _env(**syn, RUNS_OUT=out, ENTROVAMP_POTENTIAL_SHA256=own))
    assert r.returncode == 0, r.stderr
    warnings = [x for x in r.stderr.splitlines() if x.startswith("WARNING")]
    assert len(warnings) == 1 and "NOT the campaign's" in warnings[0], r.stderr
    rec = json.loads((out / "es380_agi_halpha_s3" / "launch.json").read_text())
    assert rec["potential_is_campaigns"] is False
    assert rec["potential_sha256"] == own == rec["inputs"]["model"]["sha256"]
    assert rec["campaign_potential_sha256"] == _md()["potential"]["sha256"]
    # a value that is not the file's checksum, or not a checksum at all, is refused
    for i, wrong in enumerate(("0" * 64, own.upper(), "yes")):
        out2 = tmp_path / f"runs_{i}"
        r = _launch(["halpha_s3", "--dry-run"],
                    _env(**syn, RUNS_OUT=out2, ENTROVAMP_POTENTIAL_SHA256=wrong))
        assert r.returncode == 2, wrong
        assert any("ENTROVAMP_POTENTIAL_SHA256" in x for x in _refusals(r.stderr)), r.stderr
        assert not out2.exists()


def test_committed_the_run_never_goes_into_the_data_root_or_an_input_folder(tmp_path):
    syn = _synthetic(tmp_path)
    data = tmp_path / "data"
    data.mkdir()
    # a link into the data root is resolved: the run still lands inside it
    (tmp_path / "via_link").symlink_to(data, target_is_directory=True)
    for runs_out, why in ((data / "runs", "$ENTROVAMP_DATA"),
                          (tmp_path / "via_link" / "runs", "$ENTROVAMP_DATA"),
                          # the archive holds the linked start file and a linked CV
                          (syn["archive"] / "runs", "reached through by a link"),
                          (syn["archive"], "reached through by a link"),
                          (syn["ENTROVAMP_MD"] / "agi" / "runs", "$ENTROVAMP_MD"),
                          # the potential's own folder, though it is no link
                          (syn["ENTROVAMP_POTENTIAL"].parent / "runs",
                           "the folder holding the potential")):
        r = _launch(["halpha_s3", "--dry-run"],
                    _env(**syn, RUNS_OUT=runs_out, ENTROVAMP_DATA=data))
        assert r.returncode == 2
        assert any("RUNS_OUT" in x and why in x for x in _refusals(r.stderr)), r.stderr
        assert not (runs_out / "es380_agi_halpha_s3").exists()
    # a folder of the user's own is not refused (only the synthetic potential is)
    r = _launch(["halpha_s3", "--dry-run"],
                _env(**syn, RUNS_OUT=tmp_path / "own" / "runs", ENTROVAMP_DATA=data))
    assert [x for x in _refusals(r.stderr) if "RUNS_OUT" in x] == [], r.stderr


def _ok_env(syn, **over):
    """The synthetic inputs with the opt-in for their potential: a launch that passes."""
    return _env(**syn, ENTROVAMP_POTENTIAL_SHA256=_sha256(syn["ENTROVAMP_POTENTIAL"]),
                **over)


def test_committed_launch_json_names_the_engine_and_its_environment(tmp_path):
    syn = _synthetic(tmp_path)
    setup = tmp_path / "env_lmp.sh"
    setup.write_text("export PLUMED_KERNEL=/nowhere/libplumedKernel.so\n")
    recs = {}
    for name, extra in (("with", {"ENV_SETUP": setup}), ("without", {})):
        out = tmp_path / name
        r = _launch(["halpha_s3", "--dry-run"], _ok_env(syn, RUNS_OUT=out, **extra))
        assert r.returncode == 0, r.stderr
        recs[name] = json.loads((out / "es380_agi_halpha_s3" / "launch.json").read_text())
    for rec in recs.values():
        assert rec["engine"] == {"path": str(syn["ENTROVAMP_LMP"]),
                                 "real_path": os.path.realpath(syn["ENTROVAMP_LMP"]),
                                 "sha256": _sha256(syn["ENTROVAMP_LMP"])}
    assert recs["with"]["env_setup"] == {"path": str(setup), "sha256": _sha256(setup)}
    assert recs["without"]["env_setup"] is None


# ------------------------------------------- the engine's Python, from ENV_SETUP only

def _env_dumping_engine(syn) -> None:
    """The synthetic engine writes the environment it was started with."""
    syn["ENTROVAMP_LMP"].write_text("#!/bin/sh\nenv > engine_env.txt\nexit 0\n")


def _engine_env(run: Path) -> dict:
    return dict(line.split("=", 1) for line in
                (run / "engine_env.txt").read_text().splitlines() if "=" in line)


def _caller_home(tmp_path: Path) -> Path:
    """A caller's PYTHONHOME that this Python (the package's, in the heredoc) still starts
    under, at a path of its own: a link to sys.base_prefix. (Not sys.prefix: in a venv
    that is the venv's folder, which holds no standard library, and the heredoc's Python
    then dies with "No module named 'encodings'"; under PYTHONHOME=base_prefix a venv's
    interpreter still finds its own site-packages. Outside a venv the two are equal.)"""
    home = tmp_path / "caller_home"
    if not home.exists():
        home.symlink_to(sys.base_prefix, target_is_directory=True)
    return home


def test_committed_the_callers_python_variables_do_not_reach_the_engine(tmp_path):
    # the caller's interpreter (PYTHONPATH with a checkout's src/, a PYTHONHOME of its
    # own, a VIRTUAL_ENV) is dropped before ENV_SETUP is sourced; what ENV_SETUP sets
    # is kept; launch.json names the dropped variables, not their values
    syn = _synthetic(tmp_path)
    _env_dumping_engine(syn)
    engine_py = fake_engine_python(tmp_path / "engine_env")
    caller = dict(PYTHONHOME=_caller_home(tmp_path), VIRTUAL_ENV=tmp_path / "caller_venv")
    for name, setup_text, home, source in (
            ("mliappy", f"export MLIAPPY_PYTHON='{engine_py}'\n"
                        "export PYTHONPATH=/from/env_setup\n", sys.prefix, "MLIAPPY_PYTHON"),
            ("home", f"export MLIAPPY_PYTHON='{engine_py}'\n"
                     f"export PYTHONHOME='{tmp_path / 'engine_home'}'\n",
             str(tmp_path / "engine_home"), "PYTHONHOME and MLIAPPY_PYTHON")):
        setup = tmp_path / f"setup_{name}.sh"
        setup.write_text(setup_text)
        env = _ok_env(syn, RUNS_OUT=tmp_path / name, ENV_SETUP=setup, MLIAPPY_PYTHON=None,
                      **caller)
        env["PYTHONPATH"] += os.pathsep + "/caller/path"
        r = _launch(["halpha_s3"], env)
        assert r.returncode == 0, r.stderr + r.stdout
        run = tmp_path / name / "es380_agi_halpha_s3"
        got = _engine_env(run)
        assert got["PYTHONHOME"] == home, (name, got.get("PYTHONHOME"))
        assert "VIRTUAL_ENV" not in got, name
        assert got.get("PYTHONPATH") == ("/from/env_setup" if name == "mliappy" else None)
        assert got["MLIAPPY_PYTHON"] == str(engine_py)
        ep = json.loads((run / "launch.json").read_text())["engine_python"]
        assert (ep["from"], ep["pythonhome"]) == (source, home), name
        assert ep["caller_variables_dropped"] == ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"]
        assert str(caller["PYTHONHOME"]) not in (run / "launch.json").read_text()
    # no ENV_SETUP, the caller's PYTHONHOME set and no MLIAPPY_PYTHON: the engine's own
    # default is checked (an importable python3 first on PATH), and no PYTHONHOME
    # reaches the engine
    py = fake_engine_python(tmp_path / "path_py")
    (py.parent / "python3").symlink_to(py)
    env = _ok_env(syn, RUNS_OUT=tmp_path / "none", MLIAPPY_PYTHON=None,
                  PYTHONHOME=caller["PYTHONHOME"])
    env["PATH"] = f"{py.parent}{os.pathsep}{env['PATH']}"
    r = _launch(["halpha_s3"], env)
    assert r.returncode == 0, r.stderr + r.stdout
    run = tmp_path / "none" / "es380_agi_halpha_s3"
    assert "PYTHONHOME" not in _engine_env(run)
    ep = json.loads((run / "launch.json").read_text())["engine_python"]
    assert ep["from"].startswith("python3 on PATH") and ep["pythonhome"] is None
    assert ep["caller_variables_dropped"] == ["PYTHONHOME", "PYTHONPATH"]


def test_committed_a_callers_mliappy_python_names_the_engines_python(tmp_path):
    # MLIAPPY_PYTHON exported by the caller, no ENV_SETUP: it is used, as from ENV_SETUP
    syn = _synthetic(tmp_path)
    _env_dumping_engine(syn)
    engine_py = fake_engine_python(tmp_path / "engine_env")
    out = tmp_path / "runs"
    r = _launch(["halpha_s3"], _ok_env(syn, RUNS_OUT=out, MLIAPPY_PYTHON=engine_py))
    assert r.returncode == 0, r.stderr + r.stdout
    run = out / "es380_agi_halpha_s3"
    assert _engine_env(run)["PYTHONHOME"] == sys.prefix
    ep = json.loads((run / "launch.json").read_text())["engine_python"]
    assert (ep["interpreter"], ep["from"]) == (str(engine_py), "MLIAPPY_PYTHON")


@pytest.mark.parametrize("body,stopped", [
    ("exit 1\n", True), ("exit 0\n", True), ("set -e\nfalse\n", True),
    ('set -u\necho "$ES_NO_SUCH_VARIABLE"\n', True),
    # an unset variable read without a `set -u` of its own: ENV_SETUP is sourced with
    # set +u, so this is accepted
    ('echo "$ES_NO_SUCH_VARIABLE" >/dev/null\n', False)])
def test_committed_an_env_setup_that_stops_its_shell_is_one_refusal(tmp_path, body, stopped):
    syn = _synthetic(tmp_path)
    setup = tmp_path / "env_lmp.sh"
    setup.write_text(body)
    for args in (["halpha_s3", "--dry-run"], ["halpha_s3"]):
        out = tmp_path / f"runs_{len(args)}"
        r = _launch(args, _ok_env(syn, RUNS_OUT=out, ENV_SETUP=setup))
        if not stopped:
            assert r.returncode == 0, r.stderr + r.stdout
            continue
        assert r.returncode == 2, (body, r.returncode, r.stderr)
        (ref,) = _refusals(r.stderr)
        assert f"ENV_SETUP={setup} stopped the shell it was sourced in (exit status" in ref
        assert "must not exit, nor leave `set -e` on" in ref, ref
        assert not out.exists(), body


def test_committed_an_engine_linking_another_python_version_is_refused(tmp_path):
    # readelf (a stand-in first on PATH) says the engine links libpython3.1, or this
    # Python's version; the interpreter checked is this Python: the first is refused
    # before staging in one line, the second passes and is recorded
    syn = _synthetic(tmp_path)
    bindir = tmp_path / "bin"
    bindir.mkdir()
    mine = f"libpython{sys.version_info[0]}.{sys.version_info[1]}.so.1.0"
    for links in ("libpython3.1.so.1.0", mine):
        readelf = bindir / "readelf"
        readelf.write_text("#!/bin/sh\necho ' 0x0000000000000001 (NEEDED)             "
                           f"Shared library: [{links}]'\n")
        readelf.chmod(0o755)
        out = tmp_path / f"runs_{links}"
        env = _ok_env(syn, RUNS_OUT=out)
        env["PATH"] = f"{bindir}{os.pathsep}{env['PATH']}"
        r = _launch(["halpha_s3", "--dry-run"], env)
        if links != mine:
            assert r.returncode == 2, r.stderr
            (ref,) = _refusals(r.stderr)
            assert f"links {links}" in ref and sys.version.split()[0] in ref, ref
            assert not out.exists()
        else:
            assert r.returncode == 0, r.stderr
            rec = json.loads((out / "es380_agi_halpha_s3" / "launch.json").read_text())
            assert rec["engine_python"]["engine_links"] == links


def test_committed_mliappy_python_sets_the_engines_pythonhome_and_is_recorded(tmp_path):
    # MLIAPPY_PYTHON from ENV_SETUP and no PYTHONHOME: the engine gets PYTHONHOME =
    # that interpreter's sys.prefix (here this Python's, which the stand-in wraps), and
    # launch.json says which interpreter, from what, with which PYTHONHOME
    syn = _synthetic(tmp_path)
    _env_dumping_engine(syn)
    engine_py = fake_engine_python(tmp_path / "engine_env")
    setup = tmp_path / "env_lmp.sh"
    setup.write_text(f"export MLIAPPY_PYTHON='{engine_py}'\n")
    out = tmp_path / "runs"
    r = _launch(["halpha_s3"], _ok_env(syn, RUNS_OUT=out, ENV_SETUP=setup, MLIAPPY_PYTHON=None))
    assert r.returncode == 0, r.stderr + r.stdout
    run = out / "es380_agi_halpha_s3"
    assert _engine_env(run)["PYTHONHOME"] == sys.prefix
    rec = json.loads((run / "launch.json").read_text())
    links = rec["engine_python"].pop("engine_links")
    # a shell script: no libpython to read, and launch.json says why (no readelf on
    # this PATH, or no dynamic section), never a bare null
    assert links.startswith("not read: ") and ("readelf" in links), links
    assert rec["engine_python"] == {
        "interpreter": str(engine_py), "from": "MLIAPPY_PYTHON", "pythonhome": sys.prefix,
        "sys_prefix": sys.prefix, "version": sys.version.split()[0],
        "caller_variables_dropped": ["PYTHONPATH"]}   # _env puts src/ there
    assert rec["launch_code_sha256"] == {
        "run/07_md.sh": _sha256(SCRIPT), "scripts/es_launch.sh": _sha256(LAUNCH_LIB)}


def test_committed_an_engine_python_without_lammps_is_refused_before_staging(tmp_path):
    syn = _synthetic(tmp_path)
    bad = fake_engine_python(tmp_path / "package_env", importable=False)
    setup = tmp_path / "env_lmp.sh"
    setup.write_text(f"export MLIAPPY_PYTHON='{bad}'\n")
    for args in (["halpha_s3", "--dry-run"], ["halpha_s3"]):
        out = tmp_path / "runs"
        r = _launch(args, _ok_env(syn, RUNS_OUT=out, ENV_SETUP=setup, MLIAPPY_PYTHON=None))
        assert r.returncode == 2, (args, r.stderr)
        ref = _refusals(r.stderr)
        assert len(ref) == 1, r.stderr
        assert str(bad) in ref[0] and "cannot import lammps and torch" in ref[0], ref[0]
        assert "No module named 'lammps'" in ref[0] and "set MLIAPPY_PYTHON" in ref[0]
        assert not out.exists(), args


def test_committed_with_no_engine_python_named_python3_on_path_is_checked(tmp_path):
    # neither MLIAPPY_PYTHON nor PYTHONHOME: the engine's own default, the first
    # python3 on the PATH it runs with, is checked the same way and not overridden
    syn = _synthetic(tmp_path)
    _env_dumping_engine(syn)
    for importable in (False, True):
        bindir = tmp_path / f"path_{importable}"
        py = fake_engine_python(bindir, importable=importable)
        (py.parent / "python3").symlink_to(py)
        env = _ok_env(syn, RUNS_OUT=tmp_path / f"runs_{importable}", MLIAPPY_PYTHON=None)
        env["PATH"] = f"{py.parent}{os.pathsep}{env['PATH']}"
        r = _launch(["halpha_s3"], env)
        if not importable:
            assert r.returncode == 2, r.stderr
            (ref,) = _refusals(r.stderr)
            assert str(py.parent / "python3") in ref and "python3 on PATH" in ref, ref
            assert not (tmp_path / f"runs_{importable}").exists()
        else:
            assert r.returncode == 0, r.stderr + r.stdout
            run = tmp_path / f"runs_{importable}" / "es380_agi_halpha_s3"
            assert "PYTHONHOME" not in _engine_env(run)
            ep = json.loads((run / "launch.json").read_text())["engine_python"]
            assert ep["interpreter"] == str(py.parent / "python3")
            assert ep["pythonhome"] is None and ep["from"].startswith("python3 on PATH")


def test_committed_a_run_folder_that_is_a_link_is_refused(tmp_path):
    syn = _synthetic(tmp_path)
    own = tmp_path / "own"
    own.mkdir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (own / "es380_agi_halpha_s3").symlink_to(elsewhere, target_is_directory=True)
    r = _launch(["halpha_s3", "--dry-run"], _ok_env(syn, RUNS_OUT=own))
    assert r.returncode == 2
    assert any("is a link" in x for x in _refusals(r.stderr)), r.stderr
    assert list(elsewhere.iterdir()) == []
    # a link into a protected folder is refused for that too: containment is on the
    # resolved run folder
    (own / "es380_agi_halpha_s4").symlink_to(syn["archive"], target_is_directory=True)
    r = _launch(["halpha_s4", "--dry-run"], _ok_env(syn, RUNS_OUT=own))
    ref = "\n".join(_refusals(r.stderr))
    assert "is a link" in ref and "reached through by a link" in ref, ref


def test_committed_a_deck_model_must_be_a_bare_file_name(tmp_path):
    syn = _synthetic(tmp_path)
    (tmp_path / "escape.pt").write_bytes(b"outside")
    deck = syn["DECK_DIR"] / "plumed_agi_mh1_halpha_380.dat"
    deck.write_text("s_alpha: METATOMIC MODEL=cv_agi_mh1_alpha.pt\n"
                    "s_x: METATOMIC MODEL=../../escape.pt\n"
                    "s_y: METATOMIC MODEL=/abs/escape.pt\n"
                    "s_z: METATOMIC MODEL=..\n")
    out = tmp_path / "own" / "runs"
    r = _launch(["halpha_s3", "--dry-run"], _ok_env(syn, RUNS_OUT=out))
    assert r.returncode == 2
    ref = [x for x in _refusals(r.stderr) if "bare file name" in x]
    assert len(ref) == 3 and all(m in "\n".join(ref) for m in
                                 ("MODEL=../../escape.pt", "MODEL=/abs/escape.pt",
                                  "MODEL=..")), r.stderr
    assert not out.exists()
    assert sorted(p.name for p in tmp_path.rglob("escape.pt")) == ["escape.pt"]


def test_committed_relative_roots_are_read_from_the_callers_folder(tmp_path):
    syn = _synthetic(tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "dataroot").mkdir()
    syn.pop("ENTROVAMP_MD")
    # relative ENTROVAMP_DATA and RUNS_OUT, called from tmp_path: the run is inside it
    r = _launch(["halpha_s3", "--dry-run"],
                _ok_env(syn, ENTROVAMP_MD="md", ENTROVAMP_DATA="data", RUNS_OUT="data/runs"),
                cwd=tmp_path)
    assert r.returncode == 2
    assert any("$ENTROVAMP_DATA" in x for x in _refusals(r.stderr)), r.stderr
    assert not (tmp_path / "data" / "runs").exists()
    # relative ENTROVAMP_MD finds the caller's md/ (the start configuration), and the
    # relative source roots are protected from the caller's folder too
    for var in ("ENTROVAMP_LINK_ES_RUNS_ROOT", "ENTROVAMP_LINK_ES_REPO_ROOT"):
        r = _launch(["halpha_s3", "--dry-run"],
                    _ok_env(syn, ENTROVAMP_MD="md", RUNS_OUT="tree/runs",
                            **{var: "tree", "ENTROVAMP_DATA": "dataroot"}), cwd=tmp_path)
        assert any(f"${var}" in x for x in _refusals(r.stderr)), (var, r.stderr)
    r = _launch(["halpha_s3", "--dry-run"],
                _ok_env(syn, ENTROVAMP_MD="md", RUNS_OUT="runs", ENTROVAMP_DATA="dataroot"),
                cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    rec = json.loads((tmp_path / "runs" / "es380_agi_halpha_s3" / "launch.json").read_text())
    assert rec["inputs"]["startfile"]["from"] == os.path.realpath(syn["archive"] / "final2.data")


def test_committed_linked_inputs_protect_their_folders_beyond_the_data_root(tmp_path):
    # a data root as the campaign's: run folders are LINKS into a run tree; with
    # ENTROVAMP_DATA naming an UNRELATED folder, the folder holding the link and the
    # tree folder it points to are still refused, and so is the start
    # configuration's real folder: the links protect on their own
    syn = _synthetic(tmp_path)
    tree_run = tmp_path / "tree" / "mh1_runs" / "es380_agi_halpha_s1"
    tree_run.mkdir(parents=True)
    shutil.copy(syn["DECK_DIR"] / "plumed_agi_mh1_halpha_380.dat", tree_run)
    for ph in ("alpha", "hcp"):
        (tree_run / f"cv_agi_mh1_{ph}.pt").write_bytes(ph.encode())
    biased = tmp_path / "dataroot" / "enhanced_sampling" / "AgI_380K" / "biased"
    biased.mkdir(parents=True)
    (tmp_path / "unrelated").mkdir()
    (biased / "es380_agi_halpha_s1").symlink_to(tree_run, target_is_directory=True)
    syn.update(DECK_DIR=biased / "es380_agi_halpha_s1", CV_DIR=biased / "es380_agi_halpha_s1")
    for runs_out in (biased, biased / "runs", tree_run / "runs", syn["archive"] / "runs"):
        r = _launch(["halpha_s3", "--dry-run"],
                    _ok_env(syn, RUNS_OUT=runs_out, ENTROVAMP_DATA=tmp_path / "unrelated"))
        assert r.returncode == 2, runs_out
        assert any("reached through by a link" in x for x in _refusals(r.stderr)), r.stderr
    r = _launch(["halpha_s3", "--dry-run"],
                _ok_env(syn, RUNS_OUT=tmp_path / "own", ENTROVAMP_DATA=tmp_path / "unrelated"))
    assert r.returncode == 0, r.stderr


def test_committed_a_data_root_that_does_not_exist_is_refused(tmp_path):
    # a mistyped ENTROVAMP_DATA would leave the real data root unprotected
    syn = _synthetic(tmp_path)
    (tmp_path / "dataroot").mkdir()
    out = tmp_path / "dataroot" / "runs"
    for typo in (tmp_path / "dataroot_typo", syn["ENTROVAMP_POTENTIAL"]):    # absent; a file
        r = _launch(["halpha_s3", "--dry-run"], _ok_env(syn, RUNS_OUT=out, ENTROVAMP_DATA=typo))
        assert r.returncode == 2, r.stderr
        (ref,) = _refusals(r.stderr)
        assert ref.startswith(f"REFUSE: ENTROVAMP_DATA={typo} is not an existing directory")
        assert not out.exists()


def test_committed_the_run_never_goes_into_the_repository_but_its_runs_folder(tmp_path):
    # the repository (any folder of it, relative RUNS_OUT included) is
    # refused, nothing staged; experiments/<experiment>/_runs/ (git-ignored, read by
    # no step) is the one exception -- checked on the guard itself, so that no test
    # writes into the checkout
    syn = _synthetic(tmp_path)
    for runs_out, cwd in ((REPO, REPO), (REPO / "checkpoints", REPO),
                          (REPO / "src" / "entrovamp", REPO),
                          (REPO / "figures" / "si" / "agi_msd" / "figdata", REPO),
                          (EXP, REPO), (EXP / "_deck", REPO), ("runs", EXP)):
        r = _launch(["halpha_s3", "--dry-run"], _ok_env(syn, RUNS_OUT=runs_out), cwd=cwd)
        assert r.returncode == 2, (runs_out, r.stderr)
        (ref,) = _refusals(r.stderr)
        assert "lies inside the repository" in ref and "_runs/" in ref, ref
        assert not (cwd / runs_out / "es380_agi_halpha_s3").exists(), runs_out
    assert not (EXP / "runs").exists()
    guard = _guard()
    for ok in (EXP / "_runs", EXP / "_runs" / "sub", REPO / "experiments" / "x" / "_runs"):
        assert guard.output_refusals(ok, ok / "es380_agi_halpha_s3", REPO, {}) == [], ok
    for bad in (EXP / "_deck", EXP / "runs", REPO / "_runs", REPO / "experiments" / "_runs"):
        (ref,) = guard.output_refusals(bad, bad / "es380_agi_halpha_s3", REPO, {})
        assert "lies inside the repository" in ref, bad
    # md/ keeps its own, more specific refusal (one line, not two)
    (ref,) = guard.output_refusals(REPO / "md", REPO / "md" / "x", REPO, {})
    assert "md/ (links to MD runs)" in ref


def test_committed_dot_dot_in_runs_out_is_normalised(tmp_path):
    # <potential folder>/../runs is not inside the potential's folder
    syn = _synthetic(tmp_path)
    out = syn["ENTROVAMP_POTENTIAL"].parent / ".." / "runs_beside"
    r = _launch(["halpha_s3", "--dry-run"], _ok_env(syn, RUNS_OUT=out))
    assert r.returncode == 0, r.stderr
    assert (tmp_path / "runs_beside" / "es380_agi_halpha_s3" / "launch.json").is_file()
    out = tmp_path / "x" / ".." / "potential" / "runs"          # and inside, through ..
    r = _launch(["halpha_s3", "--dry-run"], _ok_env(syn, RUNS_OUT=out))
    assert r.returncode == 2 and "the folder holding the potential" in r.stderr, r.stderr


def _guard():
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "es_output_guard", REPO / "scripts" / "es_output_guard.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_committed_env_setup_is_sourced_where_the_check_sourced_it(tmp_path):
    # the engine's ENV_SETUP is sourced in the experiment folder, as the
    # check before staging sources it; then the engine starts in the run folder
    syn = _synthetic(tmp_path)
    _env_dumping_engine(syn)
    setup = tmp_path / "env_lmp.sh"
    setup.write_text('export ES_SOURCED_IN="$PWD"\n')
    out = tmp_path / "runs"
    r = _launch(["halpha_s3"], _ok_env(syn, RUNS_OUT=out, ENV_SETUP=setup), cwd=tmp_path)
    assert r.returncode == 0, r.stderr + r.stdout
    got = _engine_env(out / "es380_agi_halpha_s3")
    assert got["ES_SOURCED_IN"] == str(EXP)
    assert got["PWD"] == str(out / "es380_agi_halpha_s3")


def test_committed_bad_arms_and_counts_and_an_ambiguous_cv_folder_are_refused(tmp_path):
    syn = _synthetic(tmp_path)
    (syn["CV_DIR"] / "cv_agi_mh1_hcp.pt").write_bytes(b"campaign-named copy")
    r = _launch(["hcp_s1", "--dry-run"],
                _env(**syn, RUNS_OUT=tmp_path / "runs", NSTEPS="1e6", DUMP_STRIDE="0"))
    ref = "\n".join(_refusals(r.stderr))
    assert r.returncode == 2
    for what in ("arm 'hcp_s1'", "NSTEPS='1e6'", "DUMP_STRIDE='0'"):
        assert what in ref, (what, ref)
    r = _launch(["halpha_s1", "--dry-run"], _env(**syn, RUNS_OUT=tmp_path / "runs"))
    ref = "\n".join(_refusals(r.stderr))
    assert "cv_agi_mh1_hcp.pt; both" in ref and "ambiguous" in ref, ref
    assert "cv_agi_mh1_alpha.pt" not in ref       # one candidate: not ambiguous


# ---------------------------------------------------------------- the recipe

def _code(path: Path) -> str:
    return "\n".join(line for line in path.read_text().splitlines()
                     if not line.lstrip().startswith("#"))


def test_committed_the_recipe_says_what_ran():
    subprocess.run(["bash", "-n", str(RECIPE)], check=True)
    cmake = re.search(r"^cmake (?:[^\n]*\\\n)*[^\n]*$", _code(RECIPE), re.M)
    assert cmake, "no cmake invocation"
    flags = set(re.findall(r"-D\s+\"?([A-Za-z_-]+(?:\$\{KOKKOS_ARCH\})?=[^\s\"]*)",
                           cmake.group(0)))
    for flag in ("CMAKE_BUILD_TYPE=Release", "PKG_KOKKOS=ON", "Kokkos_ENABLE_CUDA=ON",
                 "PKG_ML-IAP=ON", "PKG_ML-SNAP=ON", "PKG_PYTHON=ON", "MLIAP_ENABLE_PYTHON=ON",
                 "PKG_PLUMED=ON", "DOWNLOAD_PLUMED=OFF", "PLUMED_MODE=runtime",
                 "PKG_MANYBODY=ON", "PKG_EXTRA-FIX=ON", "BUILD_MPI=OFF",
                 "Kokkos_ARCH_${KOKKOS_ARCH}=ON"):
        assert flag in flags, (flag, sorted(flags))
    assert 'KOKKOS_ARCH="${KOKKOS_ARCH:-AMPERE80}"' in _code(RECIPE)
    # the potential export is the stock CLI on one head, fp32, mliap: matpes_r2scan
    # (AgI), the default and only MH1_HEAD
    assert re.search(r'mace_create_lammps_model" "\$TMP/[^"]+" \\\n\s*--head "\$MH1_HEAD" '
                     r"--dtype float32 --format mliap$", _code(RECIPE), re.M)
    assert 'MH1_HEAD="${MH1_HEAD:-matpes_r2scan}"' in _code(RECIPE)
    for head, system in (("matpes_r2scan", "es_agi"),):
        assert f"    {head}) MH1_SYSTEM={system} ;;" in _code(RECIPE), head
        pot = yaml.safe_load((REPO / "experiments" / system / "system.yaml").read_text())
        assert pot["es"]["md"]["potential"]["file"] == f"mace-mh-1_{head}-mliap_cueq_fp32.pt"
    assert ('"$LAMMPS_BUILD_DIR/mace-mh-1_${MH1_HEAD}-mliap_cueq_fp32.pt"'
            in _code(RECIPE))
    doc = ENV_DOC.read_text()
    assert "\n## The MD engine\n" in doc
    assert "This repository does not build that stack" not in doc


def test_committed_the_recipe_fixes_its_paths_first_and_exports_in_its_environment():
    code = _code(RECIPE)
    lines = code.splitlines()
    first = lines.index("set -euo pipefail") + 1
    assert re.match(r'echo ".*TRANSCRIBED from the campaign', lines[first]), lines[first]
    # every path variable is made absolute before the first use of any of them
    first_use = next(i for i, x in enumerate(lines) if x.startswith("grep -q"))
    for var in ("LAMMPS_SRC", "LAMMPS_BUILD_DIR", "PLUMED_PREFIX"):
        i = lines.index(f'{var}="$(abs "${var}")"')
        assert i < first_use, var
    assert lines.index('[ -z "${MH1_MODEL:-}" ] || MH1_MODEL="$(abs "$MH1_MODEL")"') < first_use
    assert re.search(r'\*\) MLIAP_PY="\$\(command -v "\$MLIAP_PY"\)"', code)
    empty = next(i for i, x in enumerate(lines) if 'ls -A "$LAMMPS_BUILD_DIR"' in x)
    assert empty < next(i for i, x in enumerate(lines) if x.startswith("mkdir -p \"$LAMMPS_BUILD_DIR\""))
    # the export runs after sourcing the environment file the build wrote, in a subshell
    block = code[code.index('if [ -n "${MH1_MODEL:-}" ]; then'):]
    src = block.index('source "$LAMMPS_BUILD_DIR/env_lmp.sh"')
    assert block.rfind("(\n", 0, src) != -1 and src < block.index("mace_create_lammps_model")
    text = RECIPE.read_text()
    # the public source of the foundation model: the release asset, by URL and checksum
    assert "WHERE IT COMES FROM" in text and "IS NOT RECORDED" not in text
    assert ("https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/"
            "mace-mh-1.model") in text
    assert "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47" in text
    assert "ENTROVAMP_POTENTIAL_SHA256" in text
    # the environment file it writes names the engine's Python twice, one prefix:
    # MLIAPPY_PYTHON (read by run/07_md.sh) and PYTHONHOME (read by the engine)
    env_lmp = code[code.index('cat > "$LAMMPS_BUILD_DIR/env_lmp.sh" <<EOF'):]
    env_lmp = env_lmp[:env_lmp.index("\nEOF\n")]
    assert 'export MLIAPPY_PYTHON="$MLIAP_PY"' in env_lmp
    assert 'export PYTHONHOME="$MLIAP_PREFIX"' in env_lmp
    assert "MLIAP_PREFIX=\"$(\"$MLIAP_PY\" -c 'import sys; print(sys.prefix)')\"" in code


def test_committed_no_machine_path_in_the_launch_files():
    # tests/test_package_invariants.py scans run/*.sh but not run/md/*.in or env/; an
    # absolute path into a site's tree, or a personal conda install, is what leaks
    # ("/scratch/..." is the transcription's prose for a removed path)
    for path in (SCRIPT, LAUNCH_LIB, INPUT, RECIPE, SYSTEM, ENV_DOC):
        text = path.read_text()
        for bad in (r"/scratch/\w", r"/home/\w", r"/app/\w", r"miniconda", r"~/"):
            assert not re.search(bad, text), (path.name, bad)


# ---------------------------------------------------------------- the potential

def test_committed_the_potential_is_named_never_shipped():
    pot = _md()["potential"]
    assert re.fullmatch(r"[0-9a-f]{64}", pot["sha256"]), pot["sha256"]
    try:
        files = subprocess.run(["git", "-C", str(REPO), "ls-files"], capture_output=True,
                               text=True, check=True).stdout.splitlines()
    except (OSError, subprocess.CalledProcessError):   # not a git checkout
        files = [str(p.relative_to(REPO)) for p in REPO.rglob("*") if p.is_file()
                 and ".git" not in p.parts]
    shipped = [f for f in files if Path(f).name == pot["file"]
               or re.fullmatch(r"mace.*\.(pt|model)|.*mliap.*\.pt", Path(f).name)]
    assert shipped == [], shipped

