"""docs/joint_model.md, the "Joint models" section of docs/reference.md and the "Retraining"
section of docs/experiments/es_agi.md, held to the files and the code they cite.

  * every config key the text names exists in a shipped config, in the page's worked example
    (which is trained one step here, on synthetic features), or is accepted by the code
    (checked by its effect);
  * the page's loss formula is the module's loss;
  * every cited test exists, and every bash block parses (``bash -n``), uses flags its script
    has, names md/ runs its manifest has and configs that exist.

Everything here runs on a bare clone.
"""
from __future__ import annotations

import ast
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from test_feature_head import LIBRARY_WARNINGS, Z_AG, Z_I

REPO = Path(__file__).resolve().parents[2]
DOC = (REPO / "docs" / "joint_model.md").read_text()
REFERENCE = (REPO / "docs" / "reference.md").read_text()
AGI = REPO / "experiments" / "es_agi"
AGI_README = (REPO / "docs" / "experiments" / "es_agi.md").read_text()


def _yaml(path: Path):
    return yaml.safe_load(path.read_text())


AGI_SYSTEM = _yaml(AGI / "system.yaml")


def _section(text: str, heading: str) -> str:
    """The body of a Markdown section, up to the next heading of the same or a higher level."""
    level = heading.split(" ", 1)[0]
    body = text.split(heading + "\n", 1)[1]
    stop = re.search(rf"^#{{1,{len(level)}}} ", body, flags=re.M)
    return body[:stop.start()] if stop else body


TEXTS = {"docs/joint_model.md": DOC,
         "docs/reference.md ### Joint models": _section(REFERENCE, "### Joint models"),
         "docs/experiments/es_agi.md ## Retraining": _section(AGI_README, "## Retraining")}


def _fences(text: str, lang: str) -> list[str]:
    return re.findall(rf"^```{lang}\n(.*?)^```", text, flags=re.M | re.S)


def _worked_example() -> dict:
    blocks = [b for b in _fences(DOC, "yaml") if "encoder_type: features" in b]
    assert len(blocks) == 1, "exactly one worked example (encoder_type: features)"
    return yaml.safe_load(blocks[0])


def _table(text: str, header: str) -> list[list[str]]:
    lines = text.splitlines()
    start = next(i for i, ln in enumerate(lines) if ln.startswith(header))
    rows = []
    for ln in lines[start + 2:]:
        if not ln.startswith("|"):
            break
        rows.append([c.strip() for c in ln.strip().strip("|").split("|")])
    return rows


def _flatten(d, prefix="") -> set[str]:
    keys = set()
    if isinstance(d, dict):
        for k, v in d.items():
            key = f"{prefix}{k}"
            keys.add(key)
            keys |= _flatten(v, key + ".")
    return keys


# ----------------------------------------------------------------- config keys
def _smooth_cutoff_is_read():
    from entrovamp.models.vampnet import PerSiteVAMPNet
    cfg = {"atomic_numbers": [47, 53], "num_states_per_element": {"Ag": 2},
           "get": {"dim": 8, "num_heads": 2, "n_layers": 1, "num_rbf": 4,
                   "max_radius": 4.0, "smooth_cutoff": True}}
    assert PerSiteVAMPNet(cfg).encoder.smooth_cutoff is True
    cfg["get"].pop("smooth_cutoff")
    assert PerSiteVAMPNet(cfg).encoder.smooth_cutoff is False      # the default


def _vamp2_mode_is_read():
    from entrovamp.train.runner import check_vamp2_mode
    pooled = {"data": {"npz_path": "j.npz", "mix_blocks": True}, "loss": {"vamp2": "pooled"}}
    assert check_vamp2_mode(pooled) == "pooled"
    with pytest.raises(ValueError, match="requires data.mix_blocks: true"):
        check_vamp2_mode({"data": {"npz_path": "j.npz"}, "loss": {"vamp2": "pooled"}})


#: keys no shipped config sets, accepted by the code: each checked by its effect
ACCEPTED_BY_CODE = {"model.get.smooth_cutoff": _smooth_cutoff_is_read,
                    "data.mix_blocks": _vamp2_mode_is_read, "loss.vamp2": _vamp2_mode_is_read}
#: a mapping table whose first column is not this package's keys
RESEARCH_TABLE = "| research key | here |"


def _named_keys(text: str) -> set[str]:
    if RESEARCH_TABLE in text:
        for row in _table(text, RESEARCH_TABLE):
            text = text.replace(row[0], "")
    return set(re.findall(
        r"`((?:data|model|loss|training)(?:\.[A-Za-z_0-9]+)+)(?::[^`]*)?`", text))


def test_committed_every_config_key_named_exists():
    shipped = set()
    for path in sorted(REPO.glob("experiments/*/configs/*.yaml")):
        shipped |= _flatten(_yaml(path))
    example = _flatten(_worked_example())
    named = set().union(*(_named_keys(t) for t in TEXTS.values()))
    assert {"loss.vamp2", "loss.ce_endpoints", "loss.ce_eps", "data.features_dir"} <= named
    for key in sorted(named):
        if key in ACCEPTED_BY_CODE:
            ACCEPTED_BY_CODE[key]()
            continue
        assert key in shipped or key in example, f"{key}: no config has it"


# ----------------------------------------------------------------- the formula
@pytest.mark.parametrize("endpoints", ["t", "both"])
def test_committed_the_page_formula_is_the_modules_loss(endpoints):
    """The page's L_b and its block mean, computed here with numpy from the same
    probabilities, against the module's combined per-block loss: the CE over the atoms of
    every t frame of the block's batch (and every lag frame under `both`), the class of block
    b, the max(., eps) floor, the natural log, lambda on the CE only, the mean over blocks.
    VAMP-2_b is the module's own per-block value."""
    from entrovamp.models.lit_module import PerSiteVAMPNetModule
    torch.manual_seed(0)
    lam, eps, classes = 0.7, 0.3, [[0, 1, 2], [3]]
    m = PerSiteVAMPNetModule({
        "atomic_numbers": [47] * 5, "num_states_per_element": {"Ag": 4},
        "get": {"dim": 8, "num_heads": 2, "n_layers": 1, "num_rbf": 4, "max_radius": 4.0},
        "loss": {"lambda_ce": lam, "phase_partition": classes, "phase_by_block": [0, 1],
                 "ce_endpoints": endpoints, "ce_eps": eps}})
    g = torch.Generator().manual_seed(1)
    probs = {b: tuple({"Ag": torch.softmax(3 * torch.randn(6, 5, 4, generator=g,
                                                           dtype=torch.float64), -1)}
                      for _ in range(2))
             for b in (0, 1)}
    loss = float(m._combine_blocks(probs))
    vamp2 = {b: float(v) for b, v in m._last_joint["vamp2"].items()}
    want = []
    for b, (p_t, p_lag) in probs.items():
        frames = [p_t["Ag"].numpy()] + ([p_lag["Ag"].numpy()] if endpoints == "both" else [])
        rows = np.concatenate([f.reshape(-1, 4) for f in frames])
        mass = rows[:, classes[b]].sum(-1)
        assert (mass < eps).any() and (mass > eps).any()      # the floor is exercised
        ce = -np.mean(np.log(np.maximum(mass, eps)))
        want.append(-vamp2[b] + lam * ce)
    assert loss == pytest.approx(np.mean(want), rel=1e-12)
    for text in (r"\max\Big(\sum_{k \in C_b} p_{ik},\ \epsilon\Big)",
                 "L_b = -\\mathrm{VAMP2}_b + \\lambda_{\\rm CE}\\,\\mathrm{CE}_b"):
        assert text in DOC, text


# ----------------------------------------------------------------- the worked example
def _write_features(tmp_path, frames=400, n_ag=2, n_i=2, dim=1024):
    """A joint npz with the AgI blocks' names and one float16 feature file per block; long
    enough that the 0.1 validation split outlasts the lag of 30."""
    rng = np.random.default_rng(0)
    names = [b["phase"] for b in AGI_SYSTEM["blocks"]]
    d = {"lengths": np.array([frames] * 3, dtype=np.int64),
         "phase": np.arange(3, dtype=np.int8),
         "block_names": np.array(names, dtype="U16")}
    feats = tmp_path / "features"
    feats.mkdir()
    for b in range(3):
        d[f"z_{b}"] = np.array([Z_AG] * n_ag + [Z_I] * n_i, dtype=np.int64)
        x = rng.standard_normal((frames, n_ag, dim)) + 2.0 * b
        np.save(feats / f"block{b}_Ag.npy", x.astype(np.float16))
    npz = tmp_path / "joint.npz"
    np.savez(npz, **d)
    return npz, feats


@LIBRARY_WARNINGS[0]
@LIBRARY_WARNINGS[1]
@LIBRARY_WARNINGS[2]
def test_committed_the_worked_example_trains_one_step(tmp_path, monkeypatch):
    """The page's config, as written (its `system: ../system.yaml` resolved beside the AgI
    system file), through `entrovamp train`, with only the data paths, the run folder and the
    length of the run overridden: one optimiser step, a run folder with `models/`,
    `training_config.yaml` and `train.log`, and a checkpoint that carries the system file's
    partition and the page's CE convention."""
    from entrovamp.cli import main

    npz, feats = _write_features(tmp_path)
    cfg = tmp_path / "configs" / "joint_head.yaml"
    cfg.parent.mkdir()
    (tmp_path / "system.yaml").write_text((AGI / "system.yaml").read_text())
    cfg.write_text(yaml.safe_dump(_worked_example(), sort_keys=False))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENTROVAMP_RUNS", str(tmp_path / "elsewhere"))
    assert main(["train", "-c", str(cfg),
                 "--set", f"data.npz_path={npz}", "--set", f"data.features_dir={feats}",
                 "--set", "checkpoint_dir=runs",
                 "--set", "training.num_epochs=1",
                 "--set", "training.limit_train_batches=1",
                 "--set", "training.limit_val_batches=1",
                 "--set", "training.accelerator=cpu", "--set", "training.num_workers=0",
                 "--set", "training.enable_progress_bar=false"]) in (0, None)
    assert not (tmp_path / "elsewhere").exists()      # `entrovamp train` does not read it
    (run,) = (tmp_path / "runs").iterdir()          # relative to the working directory
    assert {"models", "training_config.yaml", "train.log"} <= {p.name for p in run.iterdir()}
    (best,) = sorted((run / "models").glob("best-*.ckpt"))
    ck = torch.load(best, map_location="cpu", weights_only=False)
    assert ck["global_step"] == 1
    hp = ck["hyper_parameters"]
    assert hp["encoder_type"] == "features"
    assert hp["loss"]["phase_partition"] == [list(v) for v in
                                             AGI_SYSTEM["phase_partition"].values()]
    assert hp["loss"]["phase_by_block"] == [0, 1, 2]
    example = _worked_example()["loss"]
    assert (hp["loss"]["ce_endpoints"], hp["loss"]["ce_eps"]) == \
        (example["ce_endpoints"], example["ce_eps"])


# ----------------------------------------------------------------- cited tests, commands
def _test_names(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def test_committed_every_cited_test_exists():
    cited = set()
    for text in TEXTS.values():
        cited |= set(re.findall(r"`?(tests/(?:[a-z_]+/)*[a-z_0-9]+\.py)::([a-z_0-9]+)`?", text))
    assert cited
    for file, name in sorted(cited):
        assert name in _test_names(REPO / file), f"{file}::{name}"


def _commands(block: str) -> list[list[str]]:
    """The commands of a bash block, line continuations joined, comments dropped."""
    joined = block.replace("\\\n", " ")
    return [shlex.split(ln, comments=True) for ln in joined.splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def _build_flags() -> set[str]:
    env = dict(os.environ, PYTHONPATH=str(REPO / "src"))
    out = subprocess.run([sys.executable, str(REPO / "scripts" / "build_joint_dataset.py"),
                          "--help"], capture_output=True, text=True, check=True,
                         env=env).stdout
    return set(re.findall(r"(--[a-z-]+)", out))


def _manifest(system: str) -> dict:
    runs = _yaml(REPO / "md" / system / "results" / "manifest.yaml")["runs"]
    return {r["name"]: r for r in runs}


def test_committed_every_command_block_parses_and_names_what_exists():
    bash = shutil.which("bash")
    assert bash, "bash is needed to parse the command blocks"
    blocks = [(name, b) for name, text in TEXTS.items() for b in _fences(text, "bash")]
    assert blocks
    flags = _build_flags()
    systems = {"es/agi": AGI_SYSTEM}
    for name, block in blocks:
        p = subprocess.run([bash, "-n"], input=block, capture_output=True, text=True)
        assert p.returncode == 0, f"{name}: {p.stderr}\n{block}"
        for argv in _commands(block):
            env = [a for a in argv if re.fullmatch(r"[A-Z_]+=\S*", a)]
            argv = argv[len(env):]
            if argv[:2] == ["python", "md/link_results.py"]:
                assert argv[2] in systems and (REPO / "md" / argv[2]).is_dir()
            elif argv[:2] == ["python", "scripts/build_joint_dataset.py"]:
                used = [a for a in argv if a.startswith("--")]
                assert set(used) <= flags, (name, used)
                runs = [argv[i + 1] for i, a in enumerate(argv) if a == "--md-run"]
                system = runs[0].split("=", 1)[1].rsplit("/", 1)[0]
                manifest = _manifest(system)
                phases = []
                for r in runs:
                    phase, label = r.split("=", 1)
                    sys_name, run = label.rsplit("/", 1)
                    assert sys_name == system and run in manifest, (name, r)
                    phases.append(phase)
                assert phases == [b["phase"] for b in systems[system]["blocks"]], name
            elif argv[:2] == ["entrovamp", "train"]:
                cfg = REPO / argv[argv.index("-c") + 1]
                assert cfg.is_file(), (name, cfg)
                keys = [a.split("=", 1)[0] for i, a in enumerate(argv)
                        if i and argv[i - 1] == "--set"]
                for key in keys:
                    assert key in _flatten(_yaml(cfg)), (name, key)
            elif argv[0] == "bash":
                script = argv[1]
                assert (REPO / script).is_file() or (AGI / script).is_file(), (name, script)
            else:
                raise AssertionError(f"{name}: a command this test does not know: {argv}")
