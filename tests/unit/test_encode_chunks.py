"""A trajectory held as an ordered list of chunk files, on the encode and the cache side.

The Li3PS4 production chains are four chunk files each (``traj_c1..c4``), and the
encode cache holds one row per frame of all four end to end. Reading them takes an
EXPLICIT ordered list, never a glob: one directory holds ``c1..c4`` and a ``t2`` beside
them, and a sorted glob pairs the wrong frames with the labels without an error. The
list is checked where it can be -- the same atoms in every chunk, and as many frames
in total as the cache has rows -- and refused when it disagrees.

Bare clone: the bundled ``data/tiny`` trajectory, split into chunks in ``tmp_path``,
and a small untrained model saved as a Lightning-style checkpoint.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from entrovamp.data import EncodeCache
from entrovamp.data.encode_cache import TrajectoryFiles, npz_array

REPO = Path(__file__).resolve().parents[2]
TINY = REPO / "data" / "tiny" / "agi_hcp_400K"
SPLIT = 100          # tiny holds 182 frames: chunks of 100 and 82


def _chunks(tmp_path: Path, compressed: bool = False) -> list[Path]:
    d = np.load(TINY / "traj.npz")
    pos = d["positions"].reshape(len(d["positions"]), -1)   # (T, N*3), the cache layout
    out = []
    save = np.savez_compressed if compressed else np.savez
    for i, sl in enumerate((slice(0, SPLIT), slice(SPLIT, None))):
        p = tmp_path / f"traj_c{i + 1}.npz"
        save(p, positions=pos[sl], cells=d["cells"][sl],
             atomic_numbers=d["atomic_numbers"])
        out.append(p)
    return out


# ── reading the chunks ───────────────────────────────────────────────────────

@pytest.mark.parametrize("compressed", [False, True])
def test_npz_array_reads_a_member_without_loading_the_file(tmp_path, compressed):
    c1, _ = _chunks(tmp_path, compressed=compressed)
    arr = npz_array(c1, "positions")
    assert isinstance(arr, np.memmap) is (not compressed)
    with np.load(c1) as d:
        np.testing.assert_array_equal(np.asarray(arr), d["positions"])


def test_rows_across_a_chunk_boundary_equal_the_whole_trajectory(tmp_path):
    files = TrajectoryFiles(_chunks(tmp_path))
    d = np.load(TINY / "traj.npz")
    whole = d["positions"].reshape(len(d["positions"]), -1)
    assert files.lengths == [SPLIT, 182 - SPLIT] and files.n_frames == 182
    np.testing.assert_array_equal(files.rows("positions", 90, 120), whole[90:120])
    np.testing.assert_array_equal(files.rows("cells", 0, 182), d["cells"])
    np.testing.assert_array_equal(files.atomic_numbers, d["atomic_numbers"])


def test_chunks_with_different_atoms_are_refused(tmp_path):
    c1, c2 = _chunks(tmp_path)
    with np.load(c2) as d:
        z = d["atomic_numbers"].copy()
        z[[0, -1]] = z[[-1, 0]]
        np.savez(c2, positions=d["positions"], cells=d["cells"], atomic_numbers=z)
    with pytest.raises(ValueError, match="atomic_numbers"):
        TrajectoryFiles([c1, c2]).atomic_numbers


def test_an_empty_list_is_refused():
    with pytest.raises(ValueError, match="at least one"):
        TrajectoryFiles([])


# ── the cache side: EncodeCache over a list ──────────────────────────────────

def _run(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(TINY / "probs.npz", run / "probs.npz")
    return run


def test_cache_over_chunks_equals_the_cache_over_one_file(tmp_path):
    run = _run(tmp_path)
    one = EncodeCache(run, traj_file=TINY / "traj.npz", element="Ag")
    many = EncodeCache(run, traj_file=_chunks(tmp_path), element="Ag")
    assert many.n_frames == one.n_frames == 182
    np.testing.assert_array_equal(many.positions, one.positions)
    np.testing.assert_array_equal(many.cell, one.cell)
    assert many.traj_paths == [tmp_path / "traj_c1.npz", tmp_path / "traj_c2.npz"]


def test_cache_refuses_chunks_whose_frames_do_not_match_the_labels(tmp_path):
    """The alpha 300 K trap: c1..c4 plus a t2 in one directory. A wrong or missing
    chunk changes the frame count, and a list is refused rather than truncated."""
    run = _run(tmp_path)
    c1, _c2 = _chunks(tmp_path)
    cache = EncodeCache(run, traj_file=[c1], element="Ag")
    with pytest.raises(ValueError, match=r"100 frames.*182"):
        cache.n_frames


def test_one_file_keeps_the_overlap_rule(tmp_path):
    """A single trajectory file keeps its documented behaviour: the arrays are cut to
    the frames both files have."""
    run = _run(tmp_path)
    c1, _ = _chunks(tmp_path)
    assert EncodeCache(run, traj_file=c1, element="Ag").n_frames == SPLIT


# ── the encode side ──────────────────────────────────────────────────────────

def _checkpoint(path: Path) -> Path:
    from entrovamp.models import PerSiteVAMPNet
    z = np.load(TINY / "traj.npz")["atomic_numbers"]
    hp = {"atomic_numbers": [int(x) for x in z],
          "num_states_per_element": {"Ag": 3, "I": 1},
          "get": {"dim": 8, "num_heads": 2, "n_layers": 1, "num_rbf": 8,
                  "max_radius": 4.0}}
    torch.manual_seed(0)
    model = PerSiteVAMPNet(hp)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"hyper_parameters": hp,
                "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               path)
    return path


def test_encode_over_chunks_equals_encode_over_one_file(tmp_path):
    from entrovamp.encode import run_encode
    ckpt = _checkpoint(tmp_path / "run" / "models" / "best-epoch001-loss-1.0000.ckpt")
    chunks = _chunks(tmp_path)
    cfg = {"checkpoint": str(ckpt), "batch_size": 16,
           "data": {"data_root": str(tmp_path), "max_frames": 30}}
    one = run_encode({**cfg, "out_dir": str(tmp_path / "one"),
                      "data": {**cfg["data"], "traj_npz": [str(TINY / "traj.npz")]}})
    many = run_encode({**cfg, "out_dir": str(tmp_path / "many"),
                       "data": {**cfg["data"], "traj_npz": [c.name for c in chunks],
                                "contiguous": True}})
    a, b = np.load(one), np.load(many)
    # max_frames caps EACH file, as it does for xyz_files: 30 + 30 frames
    assert b["probs__Ag"].shape == (60, 216, 3)
    np.testing.assert_allclose(b["probs__Ag"][:30], a["probs__Ag"][:30], atol=1e-6)
    assert b["traj_lengths"].tolist() == [60]
    assert str(b["checkpoint"]) == ckpt.name
    assert [Path(f).name for f in b["traj_files"]] == ["traj_c1.npz", "traj_c2.npz"]


def test_encode_frames_of_the_second_chunk_are_the_second_chunks(tmp_path):
    """Row r of the cache is frame r of the concatenated list: chunk 2's first frame
    encodes to the same probabilities as frame 100 of the whole trajectory."""
    from entrovamp.encode import encode_trajectory, load_model, run_encode
    ckpt = _checkpoint(tmp_path / "run" / "models" / "best-epoch001-loss-1.0000.ckpt")
    _chunks(tmp_path)
    out = run_encode({"checkpoint": str(ckpt), "out_dir": str(tmp_path / "c"),
                      "data": {"data_root": str(tmp_path),
                               "traj_npz": ["traj_c1.npz", "traj_c2.npz"]},
                      "batch_size": 64})
    probs = np.load(out)["probs__Ag"]
    assert probs.shape[0] == 182
    assert np.load(out)["traj_lengths"].tolist() == [SPLIT, 182 - SPLIT]
    d = np.load(TINY / "traj.npz")
    ref = encode_trajectory(load_model(ckpt), d["positions"][SPLIT:SPLIT + 4],
                            d["cells"][SPLIT:SPLIT + 4])["Ag"]
    np.testing.assert_allclose(probs[SPLIT:SPLIT + 4], ref, atol=1e-6)


def test_encode_says_which_atoms_differ_from_the_checkpoint_and_what_to_check(tmp_path):
    """The AgI type map inverted (the trap docs/data.md records for data/tiny): the refusal
    used to end "differ: 432"; it now says how many atoms have another element, the
    first one's Z here and in the checkpoint, and that the type map is what to check."""
    from entrovamp.encode import run_encode
    ckpt = _checkpoint(tmp_path / "run" / "models" / "best-epoch001-loss-1.0000.ckpt")
    d = np.load(TINY / "traj.npz")
    z = d["atomic_numbers"]
    swapped = np.where(z == 47, 53, 47)
    np.savez(tmp_path / "swapped.npz", positions=d["positions"][:3].reshape(3, -1),
             cells=d["cells"][:3], atomic_numbers=swapped)
    with pytest.raises(ValueError) as exc:
        run_encode({"checkpoint": str(ckpt), "out_dir": str(tmp_path / "o"),
                    "data": {"data_root": str(tmp_path), "traj_npz": ["swapped.npz"]}})
    msg = str(exc.value)
    assert f"{z.size} of the {z.size} atoms have another element" in msg
    assert f"Z = {swapped[0]} here and Z = {z[0]} in the checkpoint" in msg
    assert "data.type_map" in msg and "differ:" not in msg
    # another atom count is said as such
    np.savez(tmp_path / "fewer.npz", positions=d["positions"][:3, :10].reshape(3, -1),
             cells=d["cells"][:3], atomic_numbers=z[:10])
    with pytest.raises(ValueError, match=f"has 10 atoms, the checkpoint {z.size}"):
        run_encode({"checkpoint": str(ckpt), "out_dir": str(tmp_path / "o2"),
                    "data": {"data_root": str(tmp_path), "traj_npz": ["fewer.npz"]}})


def test_encode_takes_xyz_files_or_traj_npz_not_both(tmp_path):
    from entrovamp.encode import run_encode
    ckpt = _checkpoint(tmp_path / "m.ckpt")
    with pytest.raises(KeyError, match="exactly one"):
        run_encode({"checkpoint": str(ckpt),
                    "data": {"xyz_files": ["a.dump"], "traj_npz": ["a.npz"]}})
    with pytest.raises(KeyError, match="exactly one"):
        run_encode({"checkpoint": str(ckpt), "data": {}})


def test_encode_into_a_run_folder_prepares_its_output_folders(tmp_path):
    """A run trained here becomes a full run folder at its first encode, so the
    diagnose/entropy defaults then apply to it as to a linked one."""
    from entrovamp.encode import run_encode
    ckpt = _checkpoint(tmp_path / "run" / "models" / "best-epoch001-loss-1.0000.ckpt")
    _chunks(tmp_path)
    out = run_encode({"checkpoint": str(ckpt),
                      "data": {"data_root": str(tmp_path), "traj_npz": ["traj_c1.npz"],
                               "max_frames": 5}})
    assert Path(out).parent == tmp_path / "run" / "encode_cache"
    for sub in ("diagnose", "entropy"):
        assert (tmp_path / "run" / sub).is_dir()


def test_an_encode_into_an_existing_cache_folder_prepares_nothing(tmp_path):
    """An archive's run directory already holds encode_cache/; an encode run there
    without out_dir (the old default) must not also create diagnose/ and entropy/,
    or every later diagnose would default into the archive."""
    from entrovamp.encode import run_encode
    ckpt = _checkpoint(tmp_path / "archive" / "models" / "best-epoch001-loss-1.0000.ckpt")
    (tmp_path / "archive" / "encode_cache").mkdir()
    _chunks(tmp_path)
    run_encode({"checkpoint": str(ckpt),
                "data": {"data_root": str(tmp_path), "traj_npz": ["traj_c1.npz"],
                         "max_frames": 3}})
    assert not (tmp_path / "archive" / "diagnose").exists()
    assert not (tmp_path / "archive" / "entropy").exists()


def test_an_encode_through_a_symlinked_run_folder_prepares_nothing(tmp_path, capsys):
    """A run folder that IS a symlink is somebody else's tree (an archive linked
    whole): no folder is made beside the link's real target, and one line says why."""
    from entrovamp.encode import run_encode
    real = tmp_path / "real_run"
    _checkpoint(real / "models" / "best-epoch001-loss-1.0000.ckpt")
    (tmp_path / "via").symlink_to(real)
    _chunks(tmp_path)
    run_encode({"checkpoint": str(tmp_path / "via" / "models" /
                                  "best-epoch001-loss-1.0000.ckpt"),
                "data": {"data_root": str(tmp_path), "traj_npz": ["traj_c1.npz"],
                         "max_frames": 3}})
    assert not (real / "diagnose").exists() and not (real / "entropy").exists()
    err = capsys.readouterr().err
    assert "not preparing" in err and "is a symlink" in err


def test_a_symlinked_models_folder_prepares_nothing(tmp_path, capsys):
    from entrovamp.encode import run_encode
    elsewhere = tmp_path / "archive_models"
    _checkpoint(elsewhere / "best-epoch001-loss-1.0000.ckpt")
    run = tmp_path / "run"
    run.mkdir()
    (run / "models").symlink_to(elsewhere)
    _chunks(tmp_path)
    run_encode({"checkpoint": str(run / "models" / "best-epoch001-loss-1.0000.ckpt"),
                "data": {"data_root": str(tmp_path), "traj_npz": ["traj_c1.npz"],
                         "max_frames": 3}})
    assert not (run / "diagnose").exists()
    assert "models" in capsys.readouterr().err


def test_a_symlinked_ancestor_does_not_stop_a_run_folder(tmp_path):
    """A `scratch` link in the home folder to the cluster's scratch disk: a link ABOVE
    the run folder is how
    many users reach their own disk, so it must not switch the defaults off."""
    from entrovamp.encode import run_encode
    (tmp_path / "real_disk").mkdir()
    (tmp_path / "scratch").symlink_to(tmp_path / "real_disk")
    ckpt = _checkpoint(tmp_path / "scratch" / "runs" / "r1" / "models" /
                       "best-epoch001-loss-1.0000.ckpt")
    _chunks(tmp_path)
    run_encode({"checkpoint": str(ckpt),
                "data": {"data_root": str(tmp_path), "traj_npz": ["traj_c1.npz"],
                         "max_frames": 3}})
    for sub in ("diagnose", "entropy"):
        assert (tmp_path / "scratch" / "runs" / "r1" / sub).is_dir()


def test_encode_refuses_a_trajectory_with_other_atoms_than_the_model(tmp_path):
    from entrovamp.encode import run_encode
    ckpt = _checkpoint(tmp_path / "run" / "models" / "best-epoch001-loss-1.0000.ckpt")
    c1, _ = _chunks(tmp_path)
    with np.load(c1) as d:
        z = d["atomic_numbers"].copy()
        z[[0, -1]] = z[[-1, 0]]              # same counts, wrong order
        np.savez(c1, positions=d["positions"], cells=d["cells"], atomic_numbers=z)
    with pytest.raises(ValueError, match="atomic_numbers"):
        run_encode({"checkpoint": str(ckpt), "out_dir": str(tmp_path / "o"),
                    "data": {"data_root": str(tmp_path), "traj_npz": ["traj_c1.npz"]}})


@pytest.mark.parametrize("start,stop", [(170, 190), (-1, 5), (10, 10)])
def test_rows_outside_the_trajectory_are_refused(tmp_path, start, stop):
    files = TrajectoryFiles(_chunks(tmp_path))
    with pytest.raises(ValueError, match="182"):
        files.rows("positions", start, stop)
