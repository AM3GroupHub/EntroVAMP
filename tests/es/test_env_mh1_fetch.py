"""MACE-MH-1 is fetched by a command, never shipped: env/build_lammps.sh's MH1_FETCH=1.

With the switch and no MH1_MODEL, the recipe downloads the foundation model from its
authors' release with `curl -L --fail` into the build folder, holds it to a pinned sha256,
prints the two-line licence notice and goes on to the export. No network here: `curl` is a
fake on PATH, the export tool a stub, and the engine build is skipped (MH1_EXPORT_ONLY=1).

Bare clone: it reads the recipe and runs copies of it under tmp_path.
"""
from __future__ import annotations

import hashlib
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[2]
RECIPE = REPO / "env" / "build_lammps.sh"
URL = "https://github.com/ACEsuit/mace-foundations/releases/download/mace_mh_1/mace-mh-1.model"
PINNED = "a522eb7f59c7879963d41586528f4980baf33e086c94aa92e3eafdeccad3be47"
NOTICE = [
    "MACE-MH-1 (mace-mh-1.model) is distributed by its authors under the ASL licence "
    "(academic, non-commercial use; THIRD_PARTY.md).",
    f"By setting MH1_FETCH=1 you accept that licence; this repository does not redistribute "
    f"the model, it downloads it from {URL}"]


def test_committed_the_recipe_pins_the_url_the_sha256_and_the_switch():
    text = RECIPE.read_text()
    assert f'MH1_URL="{URL}"' in text and f'MH1_SHA256="{PINNED}"' in text
    assert re.search(r'curl -L --fail -o "\$MH1_MODEL\.part" "\$MH1_URL"', text)
    assert '"${MH1_FETCH:-0}" != 1' in text and "#   MH1_FETCH " in text
    for line in NOTICE:
        assert line.replace(URL, "$MH1_URL") in text
    assert "MH1_FETCH=1 downloads mace-mh-1.model (ASL licence) from $MH1_URL" in text
    # the pinned value is the one the documents record for the release asset
    env_doc = (REPO / "docs" / "env_es.md").read_text()
    assert f"`{PINNED[:16]}...`" in env_doc and URL in env_doc
    assert "59 208 139 bytes" in env_doc


def _world(tmp_path: Path, payload: bytes, pinned: str | None = None) -> tuple[Path, dict]:
    """A copy of the recipe (pinned sha256 replaced when given), its fake inputs, a fake
    curl that writes ``payload`` and a stub export; the environment to run it in."""
    repo = tmp_path / "repo"
    (repo / "env").mkdir(parents=True)
    text = RECIPE.read_text()
    if pinned:
        text = text.replace(f'MH1_SHA256="{PINNED}"', f'MH1_SHA256="{pinned}"')
    (repo / "env" / "build_lammps.sh").write_text(text)
    src = tmp_path / "lammps" / "src"
    src.mkdir(parents=True)
    (src / "version.h").write_text('#define LAMMPS_VERSION "10 Dec 2025"\n')
    (tmp_path / "plumed" / "lib").mkdir(parents=True)
    (tmp_path / "plumed" / "lib" / "libplumedKernel.so").write_bytes(b"")
    log = tmp_path / "calls.log"
    mbin = tmp_path / "mliap" / "bin"
    mbin.mkdir(parents=True)
    tools = {
        mbin / "python": "#!/bin/sh\nexit 0\n",
        mbin / "mace_create_lammps_model":
            f'#!/bin/sh\necho "export $*" >> "{log}"\nprintf x > "$1-mliap_lammps.pt"\n',
        tmp_path / "bin" / "curl":
            f'#!/bin/sh\necho "curl $*" >> "{log}"\nout=""\nwhile [ $# -gt 0 ]; do\n'
            f'  [ "$1" = "-o" ] && out="$2"\n  shift\ndone\n'
            f'cat "{tmp_path / "payload"}" > "$out"\nexit "${{FAKE_CURL_EXIT:-0}}"\n'}
    for path, body in tools.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(body)
        path.chmod(0o755)
    (tmp_path / "payload").write_bytes(payload)
    build = tmp_path / "build"
    build.mkdir()
    (build / "lmp").write_text("#!/bin/sh\n")
    (build / "lmp").chmod(0o755)
    (build / "env_lmp.sh").write_text("")
    env = {"PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ.get('PATH', '/usr/bin:/bin')}",
           "HOME": str(tmp_path), "LAMMPS_SRC": str(src.parent),
           "LAMMPS_BUILD_DIR": str(build), "MLIAP_PY": str(mbin / "python"),
           "PLUMED_PREFIX": str(tmp_path / "plumed"), "MH1_EXPORT_ONLY": "1",
           "MH1_FETCH": "1"}
    return repo, env


def _run(repo: Path, env: dict) -> subprocess.CompletedProcess:
    return subprocess.run([shutil.which("bash"), str(repo / "env" / "build_lammps.sh")],
                          env=env, capture_output=True, text=True, timeout=60)


def _calls(tmp_path: Path) -> list[str]:
    log = tmp_path / "calls.log"
    return log.read_text().splitlines() if log.exists() else []


def test_committed_a_download_with_another_sha256_is_refused_and_not_kept(tmp_path):
    repo, env = _world(tmp_path, b"not the model\n")
    p = _run(repo, env)
    assert p.returncode == 1, p.stdout + p.stderr
    assert p.stdout.splitlines()[1:3] == NOTICE
    assert f"not the pinned {PINNED}" in p.stdout and "refused, nothing kept" in p.stdout
    assert [c.split()[0] for c in _calls(tmp_path)] == ["curl"]       # no export
    assert f"curl -L --fail -o {tmp_path / 'build' / 'mace-mh-1.model.part'} {URL}" \
        in _calls(tmp_path)
    assert sorted(f.name for f in (tmp_path / "build").iterdir()) == ["env_lmp.sh", "lmp"]


def test_committed_a_download_with_the_pinned_sha256_goes_on_to_the_export(tmp_path):
    payload = b"the foundation model, as a stand-in\n"
    repo, env = _world(tmp_path, payload, pinned=hashlib.sha256(payload).hexdigest())
    p = _run(repo, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert p.stdout.splitlines()[1:3] == NOTICE
    build = tmp_path / "build"
    assert (build / "mace-mh-1.model").read_bytes() == payload
    calls = _calls(tmp_path)
    assert calls[0].startswith("curl -L --fail ") and len(calls) == 2
    assert calls[1].startswith("export ") and "--head matpes_r2scan --dtype float32 " \
        "--format mliap" in calls[1]
    assert (build / "mace-mh-1_matpes_r2scan-mliap_cueq_fp32.pt").is_file()
    again = _run(repo, env)                          # the kept file is not fetched again
    assert again.returncode == 0 and sum(c.startswith("curl") for c in _calls(tmp_path)) == 1


def test_committed_the_fetch_never_writes_into_the_repository(tmp_path):
    repo, env = _world(tmp_path, b"x")
    inside = repo / "build"
    shutil.copytree(tmp_path / "build", inside)
    p = _run(repo, {**env, "LAMMPS_BUILD_DIR": str(inside)})
    assert p.returncode == 1 and "is inside the repository" in p.stdout
    assert _calls(tmp_path) == []


def test_committed_without_the_switch_or_a_model_nothing_is_downloaded(tmp_path):
    repo, env = _world(tmp_path, b"x")
    env.pop("MH1_FETCH")
    p = _run(repo, env)
    assert p.returncode == 1 and "needs MH1_MODEL or MH1_FETCH=1" in p.stdout
    assert _calls(tmp_path) == []


def test_committed_a_model_given_is_used_and_the_switch_ignored(tmp_path):
    repo, env = _world(tmp_path, b"x")
    model = tmp_path / "mace-mh-1.model"
    model.write_bytes(b"a copy\n")
    p = _run(repo, {**env, "MH1_MODEL": str(model)})
    assert p.returncode == 0, p.stdout + p.stderr
    assert "ASL" not in p.stdout                          # no download, no notice
    assert [c.split()[0] for c in _calls(tmp_path)] == ["export"]


def test_committed_a_kept_file_with_other_bytes_is_fetched_again(tmp_path):
    payload = b"the foundation model, as a stand-in\n"
    repo, env = _world(tmp_path, payload, pinned=hashlib.sha256(payload).hexdigest())
    (tmp_path / "build" / "mace-mh-1.model").write_bytes(b"a stale copy\n")
    p = _run(repo, env)
    assert p.returncode == 0, p.stdout + p.stderr
    assert sum(c.startswith("curl") for c in _calls(tmp_path)) == 1
    assert (tmp_path / "build" / "mace-mh-1.model").read_bytes() == payload


def test_committed_a_failed_download_keeps_nothing(tmp_path):
    repo, env = _world(tmp_path, b"half a file")
    p = _run(repo, {**env, "FAKE_CURL_EXIT": "22"})
    assert p.returncode == 1
    assert "the download of " + URL + " failed; nothing kept" in p.stdout
    assert sorted(f.name for f in (tmp_path / "build").iterdir()) == ["env_lmp.sh", "lmp"]
    assert [c.split()[0] for c in _calls(tmp_path)] == ["curl"]


def test_committed_the_fetch_comes_before_the_build():
    """A failed download or a wrong checksum is found before the build of about 23 min."""
    text = RECIPE.read_text()
    assert text.index('curl -L --fail -o "$MH1_MODEL.part"') < text.index("make -j\"$JOBS\"")
    assert text.index('make -j"$JOBS"') < text.index('"$MLIAP_BIN/mace_create_lammps_model"')
