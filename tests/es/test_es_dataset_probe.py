"""The enhanced-sampling steps that need the joint dataset (run/02_train.sh of both
experiments, es_agi's run/03_export.sh) find its path with a probe, `$ENTROVAMP_PY -c
<code> <config>`, and refuse when it is not under the data root. A probe that fails
(a non-zero exit, or no path printed) is a different fault from an absent file and is
reported as such: before, an empty probe gave "the joint dataset is not there: ."

Everything here runs on a bare clone: a fake data root in ``tmp_path``, and no
training -- each case stops before the script's first `entrovamp` call.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]

#: (script, the config its probe reads -- from the repository root, as the message
#: names it -- and the key of the dataset's path in it)
STEPS = [
    ("experiments/es_agi/run/02_train.sh", "experiments/es_agi/configs/joint_cv.yaml",
     "data.npz_path"),
    ("experiments/es_agi/run/03_export.sh", "experiments/es_agi/configs/export.yaml",
     "npz_path"),
]
IDS = ["es_agi-02_train", "es_agi-03_export"]


def _npz_path(config: str, key: str) -> str:
    node = yaml.safe_load((REPO / config).read_text())
    for k in key.split("."):
        node = node[k]
    return node


def _python_shim(tmp_path: Path, probe: str) -> Path:
    """An interpreter whose `-c` probe does `probe` and whose every other call (a
    training or an export) records itself, so a test can say none was made."""
    shim = tmp_path / "bin" / "python"
    shim.parent.mkdir()
    shim.write_text("#!/usr/bin/env bash\n"
                    'if [ "${1:-}" = "-c" ]; then\n' + probe + "fi\n"
                    f'echo "$@" >> "{tmp_path / "calls.txt"}"\n')
    shim.chmod(0o755)
    return shim


def _run(script: str, tmp_path: Path, py: Path) -> subprocess.CompletedProcess:
    env = {**os.environ, "ENTROVAMP_DATA": str(tmp_path / "data"), "ENTROVAMP_PY": str(py)}
    env.pop("ENTROVAMP_SMOKE", None)
    return subprocess.run(["bash", str(REPO / script)], env=env, cwd=tmp_path,
                          capture_output=True, text=True, timeout=60)


@pytest.mark.parametrize("script, config, key", STEPS, ids=IDS)
def test_an_absent_dataset_is_refused_naming_its_path(script, config, key, tmp_path):
    """The probe (the real interpreter) resolves the path under the data root; the
    file is not there, so the one-line refusal names that path, and nothing runs."""
    py = _python_shim(tmp_path, f'    PYTHONPATH="{REPO / "src"}${{PYTHONPATH:+:$PYTHONPATH}}" '
                                f'exec "{sys.executable}" "$@"\n')
    p = _run(script, tmp_path, py)
    want = tmp_path / "data" / _npz_path(config, key)
    assert p.returncode == 1, p.stdout + p.stderr
    assert f"the joint dataset is not there: {want}. " in p.stderr, p.stderr
    assert len(p.stderr.strip().splitlines()) == 1 and "Traceback" not in p.stderr
    assert "could not resolve" not in p.stderr
    assert not (tmp_path / "calls.txt").exists()


@pytest.mark.parametrize("probe, how, shown", [
    ('    echo "ModuleNotFoundError: No module named \'entrovamp\'" >&2; exit 1\n',
     "it exited with status 1", "    ModuleNotFoundError: No module named 'entrovamp'"),
    ("    exit 0\n", "it exited 0 but printed no path", "    (empty)"),
], ids=["probe-fails", "probe-silent"])
@pytest.mark.parametrize("script, config, key", STEPS, ids=IDS)
def test_a_failing_probe_is_not_reported_as_an_absent_dataset(script, config, key, probe,
                                                              how, shown, tmp_path):
    """The interpreter could not give the path: the message says so, names the config,
    the key and $ENTROVAMP_PY, shows the probe's stderr, and does not claim the file
    is absent."""
    py = _python_shim(tmp_path, probe)
    p = _run(script, tmp_path, py)
    step = Path(script).stem
    assert p.returncode == 1, p.stdout + p.stderr
    first, *rest = p.stderr.splitlines()
    assert first == (f"{step}: the interpreter {py} ($ENTROVAMP_PY, default python) could "
                     f"not resolve {key} of {config}: {how}. It must import entrovamp and "
                     "yaml. Its stderr:"), p.stderr
    assert rest == [shown], p.stderr
    assert "is not there" not in p.stderr
    assert not (tmp_path / "calls.txt").exists()
