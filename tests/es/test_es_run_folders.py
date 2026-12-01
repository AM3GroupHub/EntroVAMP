"""The enhanced-sampling models live in run folders, and an export config names one.

The archived joint checkpoint of the enhanced-sampling campaign is linked as a run
folder under ``checkpoints/agi_es/`` (``run/01_fetch.sh``,
by ``scripts/link_run.py``), beside where a retraining of ``configs/joint_cv.yaml``
lands, and ``export.yaml`` names its model explicitly: ``run: <system>/<run>`` plus
``checkpoint: <file name>``, so no "best checkpoint" rule ever picks one.

Bare clone (test_committed_*): where run folders resolve (``entrovamp.paths``), the
linker on the archive's flat layout and on a head file (synthetic sources in
``tmp_path``), the ``run:`` key of ``entrovamp export-cv`` on a tiny checkpoint, and the
committed configs and scripts.

Run folders linked (test_archive_*, registered in tests/conftest.py): ``entrovamp
export-cv`` from the AgI run folder gives the pinned frame-0 CVs.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import yaml

from entrovamp import runs
from entrovamp.paths import resolve_run, runs_root

REPO = Path(__file__).resolve().parents[2]
ES = {"es_agi": "agi_es"}


# ------------------------------------------------------------------ bare clone
def test_committed_runs_root_defaults_to_the_repository_checkpoints(monkeypatch):
    monkeypatch.delenv("ENTROVAMP_RUNS", raising=False)
    assert runs_root() == REPO / "checkpoints"
    assert resolve_run("agi_es/x") == REPO / "checkpoints" / "agi_es" / "x"


def test_committed_runs_root_follows_the_environment_and_absolute_passes(tmp_path,
                                                                        monkeypatch):
    monkeypatch.setenv("ENTROVAMP_RUNS", str(tmp_path / "runs"))
    assert runs_root() == tmp_path / "runs"
    assert resolve_run(Path("toy_es") / "y") == tmp_path / "runs" / "toy_es" / "y"
    assert resolve_run(tmp_path / "elsewhere") == tmp_path / "elsewhere"


def _flat_archive(root: Path) -> Path:
    """The archive's layout: checkpoints at the top level, no models/."""
    src = root / "archive" / "joint_run"
    src.mkdir(parents=True)
    (src / "best.ckpt").write_bytes(b"best")
    (src / "last.ckpt").write_bytes(b"last")
    (src / "training_config.yaml").write_text("data: {lag: 30}\n")
    (src / "logs").mkdir()
    return src


def _tree(path: Path) -> dict:
    return {str(p.relative_to(path)): (os.readlink(p) if p.is_symlink() else
                                       "dir" if p.is_dir() else p.read_bytes())
            for p in sorted(path.rglob("*"))}


def test_committed_link_run_takes_a_flat_archive_and_a_head_file(tmp_path):
    src = _flat_archive(tmp_path)
    before = _tree(src)
    done = runs.link_run(src, tmp_path / "ckpt" / "agi_es")
    run = tmp_path / "ckpt" / "agi_es" / "joint_run"
    assert done["run_folder"] == str(run)
    # the same layout as from a models/ source: models/ real, one link per checkpoint
    assert (run / "models").is_dir() and not (run / "models").is_symlink()
    assert (run / "models" / "best.ckpt").is_symlink()
    assert os.readlink(run / "models" / "best.ckpt") == str(src / "best.ckpt")
    assert (run / "models" / "last.ckpt").is_symlink()
    assert os.readlink(run / "training_config.yaml") == str(src / "training_config.yaml")
    assert (run / "diagnose").is_dir() and (run / "entropy").is_dir()
    assert not (run / "models" / "logs").exists() and not (run / "logs").exists()
    assert _tree(src) == before, "nothing written into the source"
    # a head: model_glob names the file; train.log beside it is linked as usual
    head = tmp_path / "archive" / "heads" / "kag14_mlp"
    head.mkdir(parents=True)
    (head / "head.pt").write_bytes(b"head")
    (head / "history.json").write_text("{}")
    (head / "train.log").write_text("log")
    done = runs.link_run(head, tmp_path / "ckpt" / "agi_es", model_glob="head.pt")
    hrun = tmp_path / "ckpt" / "agi_es" / "kag14_mlp"
    assert sorted(p.name for p in (hrun / "models").iterdir()) == ["head.pt"]
    assert os.readlink(hrun / "models" / "head.pt") == str(head / "head.pt")
    assert (hrun / "train.log").is_symlink()
    assert any("training_config.yaml" in m for m in done["missing"])
    # the default glob does not take a head, and a source with neither is refused
    with pytest.raises(FileNotFoundError, match="models"):
        runs.link_run(head, tmp_path / "other")
    empty = tmp_path / "archive" / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError):
        runs.link_run(empty, tmp_path / "other", model_glob="head.pt")


def test_committed_a_models_folder_wins_over_the_top_level(tmp_path):
    """When models/ exists the checkpoints come from there only (the trained layout)."""
    src = tmp_path / "src"
    (src / "models").mkdir(parents=True)
    (src / "models" / "a.ckpt").write_bytes(b"a")
    (src / "stray.ckpt").write_bytes(b"s")
    runs.link_run(src, tmp_path / "ckpt")
    assert sorted(p.name for p in (tmp_path / "ckpt" / "src" / "models").iterdir()) == \
        ["a.ckpt"]


def test_committed_the_script_takes_a_model_glob(tmp_path, capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("link_run_script_es",
                                                  REPO / "scripts" / "link_run.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    head = tmp_path / "heads" / "h1"
    head.mkdir(parents=True)
    (head / "head.pt").write_bytes(b"head")
    assert mod.main([str(head), "--root", str(tmp_path / "ckpt"),
                     "--model-glob", "head.pt"]) == 0
    assert (tmp_path / "ckpt" / "h1" / "models" / "head.pt").is_symlink()
    assert "h1" in capsys.readouterr().out


def _tiny_checkpoint(path: Path) -> Path:
    import torch

    from entrovamp.models import PerSiteVAMPNet
    hp = {"atomic_numbers": [13] * 8, "num_states_per_element": {"Al": 3},
          "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 8,
                  "max_radius": 5.0}}
    torch.manual_seed(0)
    model = PerSiteVAMPNet(hp)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hyper_parameters": hp,
                "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               path)
    return path


def test_committed_export_reads_the_checkpoint_from_the_named_run_folder(tmp_path,
                                                                        monkeypatch):
    from entrovamp import cli
    monkeypatch.setenv("ENTROVAMP_RUNS", str(tmp_path / "runs"))
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path / "no_data_root"))
    ckpt = _tiny_checkpoint(tmp_path / "runs" / "toy_es" / "r1" / "models" / "m.ckpt")
    manifest = tmp_path / "out" / "m.json"
    cfg = {"run": "toy_es/r1", "checkpoint": "m.ckpt", "symbol": "Al", "n_states": 3,
           "out": str(tmp_path / "out" / "cv.pt"), "manifest": str(manifest)}
    cli._export_cv(cfg)
    m = json.loads(manifest.read_text())
    assert (m["run"], m["checkpoint"]) == ("toy_es/r1", "m.ckpt")
    assert m["checkpoint_sha256"] == cli._sha256(ckpt)
    # without run: (null, or absent) the old rule, the checkpoint under the data root,
    # and no run key -- checked after EACH export, since both write the same manifest
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path / "runs"))
    rel = "toy_es/r1/models/m.ckpt"
    no_run = {k: v for k, v in cfg.items() if k != "run"}
    for variant in (dict(cfg, run=None, checkpoint=rel), dict(no_run, checkpoint=rel)):
        manifest.unlink()
        cli._export_cv(variant)
        m = json.loads(manifest.read_text())
        assert "run" not in m
        assert m["checkpoint"] == rel and m["checkpoint_sha256"] == cli._sha256(ckpt)


def test_committed_export_refuses_a_run_with_a_path_like_checkpoint(tmp_path,
                                                                   monkeypatch):
    from entrovamp import cli
    monkeypatch.setenv("ENTROVAMP_RUNS", str(tmp_path / "runs"))
    base = {"run": "toy_es/r1", "symbol": "Al", "n_states": 3,
            "out": str(tmp_path / "cv.pt")}
    for bad in ("models/m.ckpt", str(tmp_path / "m.ckpt")):
        with pytest.raises(SystemExit, match="file name"):
            cli._export_cv(dict(base, checkpoint=bad))
        with pytest.raises(SystemExit, match="file name"):
            cli._export_floored_kl(dict(base, checkpoint=bad, npz_path="x.npz",
                                        references=["a"], eps={"a": 0.1},
                                        out_dir=str(tmp_path / "o")))
    with pytest.raises(SystemExit, match="checkpoint not found.*01_fetch"):
        cli._export_cv(dict(base, checkpoint="m.ckpt"))
    assert not (tmp_path / "cv.pt").exists()


def test_committed_every_es_export_config_names_its_run_and_checkpoint():
    agi = yaml.safe_load((REPO / "experiments/es_agi/configs/export.yaml").read_text())
    assert (agi["run"], agi["checkpoint"]) == ("agi_es/agi_joint_kag14_mh1_380",
                                               "best-epoch007-loss-6.8509.ckpt")


def _text_files(exp: Path) -> list[Path]:
    """Committed-kind text files of an experiment; per-run scratch (_export/, _data/,
    ...) and caches are skipped."""
    out = []
    for p in sorted(exp.rglob("*")):
        rel = p.relative_to(exp).parts
        if p.is_file() and not any(part.startswith("_") for part in rel[:-1]) and \
                p.suffix in (".yaml", ".sh", ".pbs", ".in", ".py", ".md", ".json", ".dat"):
            out.append(p)
    return out


@pytest.mark.parametrize("experiment, system", sorted(ES.items()))
def test_committed_no_es_config_or_script_writes_to_retrain(experiment, system):
    exp = REPO / "experiments" / experiment
    files = _text_files(exp)
    assert any(p.name == "joint_cv.yaml" for p in files)
    hits = [f"{p.relative_to(REPO)}:{i}" for p in files
            for i, line in enumerate(p.read_text().splitlines(), 1)
            if "_retrain" in line.replace("_retrain_smoke", "")]
    assert hits == []
    cfg = yaml.safe_load((exp / "configs" / "joint_cv.yaml").read_text())
    assert cfg["checkpoint_dir"] == f"checkpoints/{system}"
    script = (exp / "run" / "02_train.sh").read_text()
    assert f"--set checkpoint_dir=checkpoints/{system}/_smoke" in script
    assert f"-c experiments/{experiment}/configs/joint_cv.yaml" in script


@pytest.mark.parametrize("experiment, system, run", [
    ("es_agi", "agi_es", "agi_joint_kag14_mh1_380")])
def test_committed_the_fetch_step_links_the_run_folder_it_exports_from(experiment,
                                                                       system, run):
    script = (REPO / "experiments" / experiment / "run" / "01_fetch.sh").read_text()
    assert "scripts/link_run.py" in script
    assert "data/released/checkpoints/enhanced_sampling" in script and f"/training/{run}" in script
    assert f'--root "$REPO/checkpoints/{system}"' in script
    assert "heads/kag14_380_mlp64_s42" in script and "--model-glob head.pt" in script
