"""The latent launch path: the engine input and run/09_md_latent.sh.

The bare-clone tests pin the rules the model's step counter needs (one fresh biased
instance, one ``run``) and the launcher's refusals that come before anything is
checked or staged.
"""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

import pytest


REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
INPUT = EXP / "run" / "md" / "es_agi_latent.in"
LAUNCH = EXP / "run" / "09_md_latent.sh"


def _active(text: str) -> list[str]:
    """Directive lines, comments and blank lines dropped, whitespace normalised;
    continuation lines (``&``) kept as they are."""
    out = []
    for ln in text.splitlines():
        s = ln.split("#", 1)[0].strip() if not ln.lstrip().startswith('"') else ln.strip()
        if s:
            out.append(" ".join(s.split()))
    return out


def test_committed_the_engine_input_keeps_the_rules_of_the_step_counter():
    lines = _active(INPUT.read_text())
    swap = lines.index("pair_style none")
    assert lines[swap + 1] == "pair_style mliap unified ${biasmodel} no"
    after = lines[swap:]
    runs = [ln for ln in after if re.match(r"(run|minimize)\b", ln)]
    assert runs == ["run ${nsteps}"]                 # one run on the biased instance
    assert lines.index("reset_timestep 0") < swap
    assert "variable mlesdeck getenv MLES_DECK" in lines
    assert "variable mlesdt getenv MLES_DT_PS" in lines
    assert not any("fix" in ln and "plumed" in ln for ln in lines)
    # no machine path and no default for anything machine-specific
    assert not re.search(r"(/home/|/scratch/|/Users/)", INPUT.read_text())
    for var in ("startfile", "model", "biasmodel"):
        assert f"variable {var} index MUST_BE_SET_WITH_-var_{var}" in lines


@pytest.mark.parametrize("hook", ["MLES_HILLS_IN", "MLES_FP_LOG", "MLES_LATENT_PROBE"])
def test_committed_the_launcher_refuses_the_models_test_hooks(hook, tmp_path):
    env = {k: v for k, v in os.environ.items() if not k.startswith("MLES_")}
    env[hook] = ""
    p = subprocess.run(["bash", str(LAUNCH), "halpha_s1", "--dry-run"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=60)
    assert p.returncode == 2 and f"REFUSE: {hook} is set" in p.stderr
    assert list(tmp_path.iterdir()) == []


def test_committed_the_launcher_refuses_a_manifest_without_the_module_hashes(tmp_path):
    """A build manifest without runtime_modules_sha256 (an older builder's, or edited)
    used to stop run/09 with a bare KeyError; it is now one refusal among the others,
    naming the file, the key and the step that writes it."""
    import hashlib
    import json
    import sys
    model = tmp_path / "m.pt"
    model.write_bytes(b"x")
    (tmp_path / "m.pt.json").write_text(json.dumps({
        "sha256": hashlib.sha256(b"x").hexdigest(),
        "potential": {"sha256": "0" * 64}, "labels": ["a"]}))
    (tmp_path / "pot.pt").write_bytes(b"p")
    lmp = tmp_path / "lmp"
    lmp.write_text("#!/bin/sh\nexit 0\n")
    lmp.chmod(0o755)
    (tmp_path / "data").mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MLES_", "ENTROVAMP_", "ES_"))}
    env.update(PATH=f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}",
               PYTHONDONTWRITEBYTECODE="1", ENTROVAMP_DATA=str(tmp_path / "data"),
               RUNS_OUT=str(tmp_path / "out"), ENTROVAMP_LMP=str(lmp),
               ENTROVAMP_POTENTIAL=str(tmp_path / "pot.pt"), LATENT_MODEL=str(model))
    p = subprocess.run(["bash", str(LAUNCH), "halpha_s1", "--dry-run"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0
    assert "Traceback" not in p.stderr and "KeyError" not in p.stderr, p.stderr
    assert (f"REFUSE: the build manifest {model}.json has no runtime_modules_sha256: "
            f"scripts/build_feature_mliap.py writes it") in p.stderr, p.stderr
    assert "run/08_mliap_latent.sh" in p.stderr
    assert not (tmp_path / "out").exists()


def test_committed_a_missing_latent_deck_names_the_step_that_writes_it(tmp_path):
    """run/09's decks are run/08's, not run/04's: the shared launch library's refusal
    names the writer the launch script exports."""
    import hashlib
    import json
    import sys
    model = tmp_path / "m.pt"
    model.write_bytes(b"x")
    (tmp_path / "m.pt.json").write_text(json.dumps({
        "sha256": hashlib.sha256(b"x").hexdigest(), "potential": {"sha256": "0" * 64},
        "labels": ["a"], "runtime_modules_sha256": {}}))
    (tmp_path / "pot.pt").write_bytes(b"p")
    lmp = tmp_path / "lmp"
    lmp.write_text("#!/bin/sh\nexit 0\n")
    lmp.chmod(0o755)
    (tmp_path / "data").mkdir()
    (tmp_path / "decks").mkdir()
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("MLES_", "ENTROVAMP_", "ES_"))}
    env.update(PATH=f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}",
               PYTHONDONTWRITEBYTECODE="1", ENTROVAMP_DATA=str(tmp_path / "data"),
               RUNS_OUT=str(tmp_path / "out"), ENTROVAMP_LMP=str(lmp),
               DECK_DIR=str(tmp_path / "decks"), ENTROVAMP_POTENTIAL=str(tmp_path / "pot.pt"),
               LATENT_MODEL=str(model))
    p = subprocess.run(["bash", str(LAUNCH), "path_hcp_s8", "--dry-run"], cwd=tmp_path,
                       env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode != 0
    deck = tmp_path / "decks" / "plumed_agi_mh1_path_hcp_ml380mlp64.dat"
    assert (f"REFUSE: deck {deck} missing (bash run/08_mliap_latent.sh writes it; "
            f"DECK_DIR moves it)") in p.stderr, p.stderr
    assert "04_deck.sh" not in p.stderr
    assert not (tmp_path / "out").exists()


def test_committed_the_launcher_names_its_inputs_by_config_not_by_path():
    text = LAUNCH.read_text()
    assert not re.search(r"(/home/|/scratch/|/Users/)", text)
    assert 'yaml.safe_load(open("configs/mliap_latent.yaml"))' in text
    assert 'source "$REPO/scripts/es_launch.sh"' in text


