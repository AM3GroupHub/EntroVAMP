"""The run folder: one directory per trained model, and the linker that builds one.

Everything here runs on a bare clone: the linker on a synthetic source tree in
``tmp_path``, the output defaults on a copy of the bundled ``data/tiny`` cache.
"""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from entrovamp import runs

REPO = Path(__file__).resolve().parents[2]
TINY = REPO / "data" / "tiny" / "agi_hcp_400K"


def _source_run(root: Path, name: str = "AgI_run_K4", *, cache: bool = True,
                config: bool = True) -> Path:
    """A research-code run directory: models/, training_config.yaml, encode_cache/."""
    src = root / "archive" / name
    (src / "models").mkdir(parents=True)
    for f in ("best-epoch048-loss-1.9868.ckpt", "best-epoch049-loss-1.9868.ckpt",
              "last.ckpt"):
        (src / "models" / f).write_bytes(b"ckpt " + f.encode())
    if config:
        (src / "training_config.yaml").write_text("data: {lag: 30}\n")
    if cache:
        (src / "encode_cache").mkdir()
        (src / "encode_cache" / "encode_abc.npz").write_bytes(b"npz")
    (src / "logs").mkdir()
    return src


def _tree(path: Path) -> dict:
    """Every entry under ``path``, symlinks included, with what it points at."""
    out = {}
    for p in sorted(path.rglob("*")):
        rel = str(p.relative_to(path))
        out[rel] = (os.readlink(p) if p.is_symlink() else
                    "dir" if p.is_dir() else p.read_bytes())
    return out


# ── layout ───────────────────────────────────────────────────────────────────

def test_run_folder_is_the_parent_of_an_encode_cache_dir(tmp_path):
    run = tmp_path / "run"
    (run / "encode_cache").mkdir(parents=True)
    assert runs.run_folder(run / "encode_cache") == run
    assert runs.run_folder(run) == run


def test_defaults_exist_only_where_the_output_folder_does(tmp_path):
    run = tmp_path / "run"
    (run / "encode_cache").mkdir(parents=True)
    # an archive run directory, or the bundled tiny cache: nothing is written there
    assert runs.default_diagnose_out(run) is None
    assert runs.default_entropy_out(run / "encode_cache", "Ag") is None
    runs.prepare(run)
    assert runs.default_diagnose_out(run) == run / "diagnose" / "diagnosis.json"
    assert runs.default_diagnose_out(run / "encode_cache") == (
        run / "diagnose" / "diagnosis.json")
    assert runs.default_entropy_out(run, "Ag") == run / "entropy" / "entropy_Ag.json"


# ── the linker ───────────────────────────────────────────────────────────────

def test_link_run_builds_the_layout_by_symlink(tmp_path):
    src = _source_run(tmp_path)
    before = _tree(src)
    done = runs.link_run(src, tmp_path / "ckpt", encode_cache=True)
    dest = tmp_path / "ckpt" / "AgI_run_K4"
    assert done["run_folder"] == str(dest)
    # checkpoints and config are symlinks to the source files; models/ is a real dir
    assert (dest / "models").is_dir() and not (dest / "models").is_symlink()
    for f in ("best-epoch048-loss-1.9868.ckpt", "best-epoch049-loss-1.9868.ckpt",
              "last.ckpt"):
        link = dest / "models" / f
        assert link.is_symlink() and link.resolve() == (src / "models" / f).resolve()
    assert (dest / "training_config.yaml").resolve() == (
        src / "training_config.yaml").resolve()
    # the encode cache: a REAL directory of per-file links, so a new encode written
    # into it can never land in the source
    assert (dest / "encode_cache").is_dir() and not (dest / "encode_cache").is_symlink()
    assert (dest / "encode_cache" / "encode_abc.npz").is_symlink()
    # the output folders are real and writable
    for sub in ("diagnose", "entropy"):
        assert (dest / sub).is_dir() and not (dest / sub).is_symlink()
        (dest / sub / "probe").write_text("x")
    # the source is untouched
    assert _tree(src) == before


def test_link_run_without_encode_cache_links_none(tmp_path):
    src = _source_run(tmp_path)
    runs.link_run(src, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt" / "AgI_run_K4" / "encode_cache").exists()


def test_link_run_is_idempotent(tmp_path):
    src = _source_run(tmp_path)
    runs.link_run(src, tmp_path / "ckpt", encode_cache=True)
    first = _tree(tmp_path / "ckpt")
    again = runs.link_run(src, tmp_path / "ckpt", encode_cache=True)
    assert _tree(tmp_path / "ckpt") == first
    assert again["created"] == []


def test_link_run_takes_a_name(tmp_path):
    src = _source_run(tmp_path)
    runs.link_run(src, tmp_path / "ckpt", name="gamma_600K_K2")
    assert (tmp_path / "ckpt" / "gamma_600K_K2" / "models" / "last.ckpt").is_symlink()


def test_link_run_refuses_to_overwrite_a_regular_file(tmp_path):
    src = _source_run(tmp_path)
    dest = tmp_path / "ckpt" / "AgI_run_K4"
    dest.mkdir(parents=True)
    (dest / "training_config.yaml").write_text("mine\n")
    with pytest.raises(FileExistsError, match="training_config.yaml"):
        runs.link_run(src, tmp_path / "ckpt")
    assert (dest / "training_config.yaml").read_text() == "mine\n"


def test_link_run_refuses_a_link_that_points_elsewhere(tmp_path):
    src = _source_run(tmp_path)
    other = _source_run(tmp_path, name="other")
    runs.link_run(other, tmp_path / "ckpt", name="AgI_run_K4")
    with pytest.raises(FileExistsError, match="points at"):
        runs.link_run(src, tmp_path / "ckpt")


def test_link_run_refuses_a_destination_inside_the_source(tmp_path):
    src = _source_run(tmp_path)
    before = _tree(src)
    with pytest.raises(ValueError, match="inside the source"):
        runs.link_run(src, src / "linked")
    assert _tree(src) == before


def test_link_run_refuses_a_directory_without_checkpoints(tmp_path):
    empty = tmp_path / "not_a_run"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="models"):
        runs.link_run(empty, tmp_path / "ckpt")


def test_link_run_without_a_training_config_says_so(tmp_path):
    src = _source_run(tmp_path, config=False)
    done = runs.link_run(src, tmp_path / "ckpt")
    assert not (tmp_path / "ckpt" / "AgI_run_K4" / "training_config.yaml").exists()
    assert any("training_config.yaml" in m for m in done["missing"])


def test_the_script_is_a_thin_wrapper(tmp_path, capsys):
    spec = importlib.util.spec_from_file_location("link_run_script",
                                                  REPO / "scripts" / "link_run.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    src = _source_run(tmp_path)
    assert mod.main([str(src), "--root", str(tmp_path / "ckpt"), "--encode-cache"]) == 0
    assert (tmp_path / "ckpt" / "AgI_run_K4" / "encode_cache" / "encode_abc.npz").is_symlink()
    assert "AgI_run_K4" in capsys.readouterr().out


def _git(*args) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)


@pytest.mark.parametrize("rel, ignored", [
    ("checkpoints/agi/AgI_run_K4/models/last.ckpt", True),
    ("checkpoints/li3ps4/alpha_Li_300K_K4/encode_cache/encode_abc.npz", True),
    ("checkpoints/li3ps4", True),             # a <system> that is itself a symlink
    ("checkpoints/README.md", False),
    ("data/canonical", True),
    ("data/tiny/README.md", False),
])
def test_gitignore_keeps_run_folders_out_of_git_and_the_readme_in(rel, ignored):
    """Run folders live in the top-level checkpoints/<system>/<run>/ (linked or trained
    there), never committed; only checkpoints/README.md is."""
    r = _git("check-ignore", "-q", "--no-index", rel)
    assert (r.returncode == 0) is ignored, rel


def test_checkpoints_commits_only_its_readme():
    assert _git("ls-files", "checkpoints").stdout.split() == ["checkpoints/README.md"]


@pytest.mark.parametrize("experiment, system", [("entropy_agi", "agi"),
                                                ("entropy_lps", "li3ps4"),
                                                ("es_agi", "agi_es")])
def test_the_shipped_train_configs_train_where_linked_runs_live(experiment, system,
                                                                tmp_path):
    """`checkpoint_dir` is relative to the working directory, and run/02_train.sh runs
    from the repository root, so every shipped train config of the worked systems
    lands in checkpoints/<system>/, beside the run folders the linkers make there.
    The enhanced-sampling experiment's one train config is named joint_cv.yaml."""
    import yaml
    exp = REPO / "experiments" / experiment
    configs = sorted([*(exp / "configs").glob("train_*.yaml"),
                      *(exp / "configs").glob("joint_cv.yaml")])
    assert configs
    for cfg in configs:
        assert yaml.safe_load(cfg.read_text())["checkpoint_dir"] == \
            f"checkpoints/{system}", cfg.name
    calls = _run_train_script_with_a_recording_python(exp, tmp_path)
    given = sorted((Path(c["cwd"]) / c["config"]).resolve() for c in calls)
    assert given == [c.resolve() for c in configs], calls
    for call in calls:
        # where the runner would put the run: checkpoint_dir against the working dir
        cfg = Path(call["cwd"]) / call["config"]
        ckpt_dir = yaml.safe_load(cfg.read_text())["checkpoint_dir"]
        assert (Path(call["cwd"]) / ckpt_dir).resolve() == \
            (REPO / "checkpoints" / system).resolve(), call


def _run_train_script_with_a_recording_python(exp: Path, tmp_path: Path) -> list[dict]:
    """Run the SHIPPED run/02_train.sh with a `python` on PATH that trains nothing and
    records, per call, the working directory and the config given after -c (as given:
    relative to that directory or absolute). The enhanced-sampling scripts refuse to
    run without a data root, and run `$ENTROVAMP_PY` when set: both are provided.

    They also refuse when the joint dataset their config names is not under the data
    root, and find its path by running the interpreter's own `-c <code>`: the shim hands
    such a call to the real interpreter (with this checkout's src/ first on its path),
    so the script resolves the real path under the fake root, and the dataset file every
    config names (data.npz_path, relative to the root) is created there, empty."""
    import yaml
    data = tmp_path / "data"
    for cfg in (exp / "configs").glob("*.yaml"):
        npz = ((yaml.safe_load(cfg.read_text()) or {}).get("data") or {}).get("npz_path")
        if npz and not Path(npz).is_absolute():
            (data / npz).parent.mkdir(parents=True, exist_ok=True)
            (data / npz).touch()
    log = tmp_path / "calls.jsonl"
    shim = tmp_path / "bin"
    shim.mkdir()
    (shim / "python").write_text(
        "#!/usr/bin/env bash\n"
        'if [ "${1:-}" = "-c" ]; then\n'
        f'    PYTHONPATH="{REPO / "src"}${{PYTHONPATH:+:$PYTHONPATH}}" '
        f'exec "{sys.executable}" "$@"\n'
        "fi\n"
        'cfg=""; while [ $# -gt 0 ]; do [ "$1" = "-c" ] && cfg="$2"; shift; done\n'
        f'printf \'{{"cwd": "%s", "config": "%s"}}\\n\' "$PWD" "$cfg" >> "{log}"\n')
    (shim / "python").chmod(0o755)
    env = {**os.environ, "PATH": f"{shim}{os.pathsep}{os.environ['PATH']}",
           "ENTROVAMP_DATA": str(data), "ENTROVAMP_PY": str(shim / "python")}
    env.pop("ENTROVAMP_SMOKE", None)
    r = subprocess.run(["bash", str(exp / "run" / "02_train.sh")], env=env, cwd=tmp_path,
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stdout + r.stderr
    return [json.loads(line) for line in log.read_text().splitlines()]


def test_data_is_the_toy_dataset_and_the_released_set_only():
    """data/ holds data/tiny/, the released enhanced-sampling set under data/released/ (each
    file at data/released/<its manifest path>) and the two files that describe the data; run
    folders and trajectory caches have their own folders (checkpoints/, md/<system>/cache/)."""
    tracked = _git("ls-files", "data").stdout.split()
    assert tracked, "git ls-files found nothing under data/"
    manifest = json.loads((REPO / "data" / "released" / "manifest.json").read_text())
    released = {f"data/released/{f['path']}" for spec in manifest["experiments"].values()
                for f in spec.get("files", [])}
    extra = [f for f in tracked if not f.startswith("data/tiny/") and f not in released
             and f not in ("data/README.md", "data/released/manifest.json")]
    assert extra == []


# ── the output defaults, on the bundled tiny cache ───────────────────────────

def _tiny_run(tmp_path: Path, *, prepared: bool) -> Path:
    run = tmp_path / "agi_tiny_run"
    (run / "encode_cache").mkdir(parents=True)
    shutil.copy(TINY / "probs.npz", run / "encode_cache" / "encode_tiny.npz")
    shutil.copy(TINY / "traj.npz", run / "traj.npz")
    if prepared:
        runs.prepare(run)
    return run


def test_diagnose_writes_into_the_run_folder_by_default(tmp_path):
    from entrovamp.diagnose import run_diagnose
    run = _tiny_run(tmp_path, prepared=True)
    rep = run_diagnose({"run_dir": str(run), "element": "Ag", "sieve_frames": 100})
    assert rep["written_to"] == str(run / "diagnose" / "diagnosis.json")
    assert json.loads((run / "diagnose" / "diagnosis.json").read_text())["K"] == 4
    assert (run / "diagnose" / "diagnosis.log").is_file()


def test_entropy_writes_into_the_run_folder_by_default(tmp_path):
    from entrovamp.entropy.pipeline import run_entropy
    run = _tiny_run(tmp_path, prepared=True)
    rep = run_entropy({"run_dir": str(run / "encode_cache"),
                       "traj_file": str(run / "traj.npz"), "element": "Ag",
                       "sieve_frames": 100, "m": 12})
    target = run / "entropy" / "entropy_Ag.json"
    assert rep["written_to"] == str(target)
    assert json.loads(target.read_text())["S_atom"] == pytest.approx(rep["S_atom"])


def test_an_explicit_path_still_wins(tmp_path, monkeypatch):
    from entrovamp.diagnose import run_diagnose
    from entrovamp.entropy.pipeline import run_entropy
    run = _tiny_run(tmp_path, prepared=True)
    monkeypatch.chdir(tmp_path)
    cfg = {"run_dir": str(run), "element": "Ag", "sieve_frames": 100,
           "traj_file": str(run / "traj.npz"), "m": 12}
    ent = run_entropy({**cfg, "out": str(tmp_path / "fig" / "e.json")})
    assert ent["written_to"] == str(tmp_path / "fig" / "e.json")
    # diagnose with an entropy `out` keeps its old home, diagnose/<basename of out>
    diag = run_diagnose({**cfg, "out": str(tmp_path / "fig" / "e.json")})
    assert diag["written_to"] == str(Path("diagnose") / "e.json")
    assert (tmp_path / "diagnose" / "e.log").is_file()
    diag = run_diagnose({**cfg, "diagnose_out": str(tmp_path / "d" / "x.json")})
    assert diag["written_to"] == str(tmp_path / "d" / "x.json")
    assert not any((run / "diagnose").iterdir())
    # the entropy diagnose computes goes where `entrovamp entropy` without an `out`
    # writes it, the run folder's entropy/, and never to the config's `out`
    assert sorted(p.name for p in (run / "entropy").iterdir()) == ["entropy_Ag.json"]
    assert diag["entropy"]["path"] == str(run / "entropy" / "entropy_Ag.json")
    assert ent["S_config"] == pytest.approx(diag["entropy"]["S_config"])


def test_an_unprepared_run_directory_gets_nothing_written(tmp_path):
    """An archive's run directory has no diagnose/ or entropy/ folder: nothing is
    written into it, exactly as before the run folder existed."""
    from entrovamp.diagnose import run_diagnose
    from entrovamp.entropy.pipeline import run_entropy
    run = _tiny_run(tmp_path, prepared=False)
    before = _tree(run)
    assert "written_to" not in run_diagnose({"run_dir": str(run), "element": "Ag",
                                             "sieve_frames": 100})
    assert "written_to" not in run_entropy({"run_dir": str(run), "element": "Ag",
                                            "traj_file": str(run / "traj.npz"),
                                            "sieve_frames": 100, "m": 12})
    assert _tree(run) == before
