from pathlib import Path

import pytest

from entrovamp import constants, paths


def test_absolute_paths_pass_through():
    assert paths.resolve("/tmp/x.dump") == Path("/tmp/x.dump")


def test_relative_paths_join_data_root(tmp_path, monkeypatch):
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    assert paths.resolve("AgI/alpha.dump") == tmp_path / "AgI" / "alpha.dump"


def test_env_var_beats_yaml(tmp_path, monkeypatch):
    (tmp_path / "data_roots.yaml").write_text("data_root: /from/yaml\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ENTROVAMP_DATA", "/from/env")
    assert paths.data_root() == Path("/from/env")


def test_yaml_used_when_env_absent(tmp_path, monkeypatch):
    (tmp_path / "data_roots.yaml").write_text("data_root: /from/yaml\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENTROVAMP_DATA", raising=False)
    assert paths.data_root() == Path("/from/yaml")


def test_an_installed_package_falls_back_to_the_working_directory(tmp_path, monkeypatch):
    """Outside a source checkout (``pip install .``) the package's grandparent is the
    site-packages' parent, not a repository: the fallbacks are the working directory
    and its ``checkpoints/``, as the --help epilog and the README say."""
    assert paths._IN_CHECKOUT                       # these tests run in a checkout
    monkeypatch.setattr(paths, "_IN_CHECKOUT", False)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENTROVAMP_DATA", raising=False)
    monkeypatch.delenv("ENTROVAMP_RUNS", raising=False)
    assert paths.data_root() == tmp_path
    assert paths.runs_root() == tmp_path / "checkpoints"


def test_falls_back_to_bundled_tiny(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("ENTROVAMP_DATA", raising=False)
    root = paths.data_root()
    assert root.name == "tiny"
    # Naming a file, not just the directory: this test passed for a while against
    # an empty data/tiny, so it asserted the fallback resolved and nothing about
    # the fallback being usable.
    assert root.is_dir()
    assert (root / "agi_hcp_400K" / "probs.npz").is_file()


def test_constants():
    assert constants.R_GAS == pytest.approx(8.314462618)
    assert constants.Z_OF["Ag"] == 47
    assert constants.Z_OF["Li"] == 3
    assert constants.ORTHO_REL_TOL == pytest.approx(1e-3)
