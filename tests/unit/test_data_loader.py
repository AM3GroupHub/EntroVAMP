"""Trajectory loading: the dump parser, the concurrent-safe cache, the encode cache.

The cache tests are ported from the authors' research code
(imports rewritten): the trajectory cache must survive concurrent use, so a
half-written or corrupt cache is re-parsed rather than crashing the run, and
writes land atomically -- no *.tmp left behind, no partial file ever visible
under the final name.
"""
import os
from pathlib import Path

import numpy as np
import pytest

from entrovamp.data import EncodeCache, parse_lammps_dump
from entrovamp.data.dataset import _cache_path, load_xyz_trajectories


def _write_dump(path, n_frames=4, n_atoms=3, velocities=False, reverse_ids=False):
    """A minimal orthorhombic LAMMPS text dump.

    ``reverse_ids`` writes the atom lines in descending id order, which is what
    a multi-rank LAMMPS run produces and what the parser has to undo.
    """
    cols = "id type xu yu zu" + (" vx vy vz" if velocities else "")
    lines = []
    for i in range(n_frames):
        lines += ["ITEM: TIMESTEP", str(6 * i),
                  "ITEM: NUMBER OF ATOMS", str(n_atoms),
                  "ITEM: BOX BOUNDS pp pp pp", "0 10", "0 10", "0 10",
                  f"ITEM: ATOMS {cols}"]
        order = range(n_atoms - 1, -1, -1) if reverse_ids else range(n_atoms)
        for a in order:
            row = f"{a + 1} 1 {a + 0.1 * i:.3f} 0.0 0.0"
            if velocities:
                row += f" {a + 100 * i}.0 -1.0 2.0"
            lines.append(row)
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


@pytest.fixture
def root(tmp_path):
    _write_dump(tmp_path / "t.dump")
    return str(tmp_path)


# ── dump parser ──────────────────────────────────────────────────────────

def test_parse_positions_cells_and_timesteps(tmp_path):
    path = tmp_path / "t.dump"
    _write_dump(path, n_frames=5, n_atoms=3)
    out = parse_lammps_dump(path, type_map={1: 8}, n_workers=1)
    assert out["positions"].shape == (5, 9)
    assert out["cells"].shape == (5, 3, 3)
    assert np.allclose(out["cells"][0], np.eye(3) * 10.0)
    assert list(out["atomic_numbers"]) == [8, 8, 8]
    assert list(out["timesteps"]) == [0, 6, 12, 18, 24]
    assert "velocities" not in out
    # atom a sits at x = a + 0.1 * frame
    assert out["positions"][2].reshape(3, 3)[:, 0] == pytest.approx([0.2, 1.2, 2.2])


def test_parse_reads_velocities_in_reference_id_order(tmp_path):
    path = tmp_path / "v.dump"
    _write_dump(path, n_frames=3, n_atoms=4, velocities=True, reverse_ids=True)
    out = parse_lammps_dump(path, type_map={1: 8}, n_workers=1, need_velocities=True)
    assert out["velocities"].shape == (3, 4, 3)
    # vx = atom_index + 100 * frame even though the file lists ids descending,
    # so row i is atom i in every frame -- the invariant a VACF depends on.
    for frame in range(3):
        assert out["velocities"][frame, :, 0] == pytest.approx(
            [a + 100 * frame for a in range(4)])
        assert np.all(out["velocities"][frame, :, 1] == -1.0)
        assert np.all(out["velocities"][frame, :, 2] == 2.0)
    # and positions came back in the same order
    assert out["positions"][1].reshape(4, 3)[:, 0] == pytest.approx([0.1, 1.1, 2.1, 3.1])


def test_velocities_requested_but_absent_is_an_error(tmp_path):
    path = tmp_path / "novel.dump"
    _write_dump(path, n_frames=2, n_atoms=2, velocities=False)
    with pytest.raises(ValueError, match="vx"):
        parse_lammps_dump(path, type_map={1: 8}, n_workers=1, need_velocities=True)


@pytest.mark.parametrize("n_workers", [1, 4])
def test_a_type_the_map_does_not_name_is_refused_by_name(tmp_path, n_workers):
    """It used to be a bare `KeyError: 1` from inside the parser; now a ValueError that
    names the type(s) and where to add them, which the commands print as one line."""
    path = tmp_path / "t.dump"
    _write_dump(path, n_frames=12, n_atoms=3)
    with pytest.raises(ValueError, match=r"LAMMPS type\(s\) \[1\] have no element") as exc:
        parse_lammps_dump(path, type_map={2: 8}, n_workers=n_workers)
    assert "system.yaml's type_map" in str(exc.value)


def test_the_frame_stream_refuses_an_unnamed_type_the_same_way(tmp_path):
    from entrovamp.data import LammpsFrameStream
    path = tmp_path / "v.dump"
    _write_dump(path, n_frames=3, n_atoms=2, velocities=True)
    with pytest.raises(ValueError, match=r"LAMMPS type\(s\) \[1\] have no element"):
        list(LammpsFrameStream([path], type_map={2: 8}))


def test_multiprocess_parse_matches_single_process(tmp_path):
    path = tmp_path / "m.dump"
    _write_dump(path, n_frames=12, n_atoms=3, velocities=True)
    one = parse_lammps_dump(path, type_map={1: 8}, n_workers=1, need_velocities=True)
    many = parse_lammps_dump(path, type_map={1: 8}, n_workers=4, need_velocities=True)
    for key in ("positions", "cells", "atomic_numbers", "timesteps", "velocities"):
        assert np.array_equal(one[key], many[key]), key


# ── trajectory cache (ported) ────────────────────────────────────────────

def test_corrupt_cache_is_reparsed(root):
    tm = {1: 3}
    pos, _, _, tl = load_xyz_trajectories(root, ["t.dump"], type_map=tm, use_cache=True)
    cache = _cache_path(root, "t.dump")
    assert os.path.exists(cache)
    # simulate a writer caught mid-write: truncate to a non-zip prefix, newer than the dump
    with open(cache, "wb") as fh:
        fh.write(b"PK\x03\x04garbage")
    os.utime(cache, None)
    pos2, _, _, tl2 = load_xyz_trajectories(root, ["t.dump"], type_map=tm, use_cache=True)
    assert list(tl2) == list(tl) and np.allclose(pos2, pos)
    # and the re-parse rewrote a readable cache
    np.load(cache)["positions"]


def test_cache_write_is_atomic(root):
    load_xyz_trajectories(root, ["t.dump"], type_map={1: 3}, use_cache=True)
    leftovers = [f for f in os.listdir(root) if f.endswith(".tmp")]
    assert leftovers == []


def test_no_cache_is_written_into_md_results_and_cache_dir_moves_it(tmp_path):
    """A config whose data_root is md/<system>/results leaves no multi-GB .cache_*.npz
    among the links (md/ holds nothing over 1 MB). The default
    location elsewhere is unchanged, so every existing cache path stays valid."""
    results = tmp_path / "md" / "agi" / "results"
    results.mkdir(parents=True)
    _write_dump(results / "t.dump")
    pos, _, _, _ = load_xyz_trajectories(str(results), ["t.dump"], type_map={1: 3})
    assert [f.name for f in results.iterdir()] == ["t.dump"]
    cache_dir = tmp_path / "caches"
    pos2, _, _, _ = load_xyz_trajectories(str(results), ["t.dump"], type_map={1: 3},
                                          cache_dir=str(cache_dir))
    assert np.array_equal(pos, pos2)
    moved = Path(_cache_path(results, "t.dump", None, cache_dir))
    assert moved.parent == cache_dir and moved.is_file()
    assert [f.name for f in cache_dir.iterdir()] == [moved.name]
    assert _cache_path(tmp_path, "t.dump") == str(tmp_path / ".cache_t.npz")


def test_two_data_roots_do_not_share_a_cache_in_cache_dir(tmp_path):
    """With data.cache_dir the cache is not named from the file name alone: a second
    root's t.dump (same type map, older than the first root's cache) is not answered
    with the first root's frames."""
    cache_dir = tmp_path / "caches"
    direct = {}
    for name, n_frames in (("runA", 4), ("runB", 6)):     # both written before any cache
        (tmp_path / name).mkdir()
        _write_dump(tmp_path / name / "t.dump", n_frames=n_frames)
        direct[name] = load_xyz_trajectories(str(tmp_path / name), ["t.dump"],
                                             type_map={1: 3}, use_cache=False)[0]
    assert direct["runA"].shape != direct["runB"].shape
    for name in ("runA", "runB"):
        for _ in range(2):                                # writes the cache, then reads it
            pos = load_xyz_trajectories(str(tmp_path / name), ["t.dump"], type_map={1: 3},
                                        cache_dir=str(cache_dir))[0]
            assert np.array_equal(pos, direct[name]), name
    assert len(list(cache_dir.iterdir())) == 2


# ── encode cache ─────────────────────────────────────────────────────────

def _write_encode_run(run_dir, n_frames=6, n_mobile=4, n_frozen=2, K=3):
    """A run directory in the layout the encoding pipeline writes."""
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "encode_cache").mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    probs = rng.random((n_frames, n_mobile, K)).astype(np.float32)
    probs /= probs.sum(axis=-1, keepdims=True)
    np.savez(
        run_dir / "encode_cache" / "encode_deadbeef0000.npz",
        traj_lengths=np.asarray([n_frames], dtype=np.int64),
        element_symbols=np.asarray(["O", "H"]),
        n_per_e_keys=np.asarray(["O", "H"]),
        n_per_e_values=np.asarray([n_mobile, n_frozen], dtype=np.int64),
        cache_key=np.asarray("deadbeef0000"),
        probs__O=probs,
        probs__H=np.ones((n_frames, n_frozen, 1), dtype=np.float32),
    )
    n_total = n_mobile + n_frozen
    positions = rng.random((n_frames, n_total * 3)).astype(np.float32) * 10.0
    cells = np.tile(np.eye(3, dtype=np.float32) * 10.0, (n_frames, 1, 1))
    np.savez(
        run_dir / ".cache_traj.npz",
        positions=positions, cells=cells,
        atomic_numbers=np.asarray([8] * n_mobile + [1] * n_frozen, dtype=np.int64),
        type_map_fp=np.asarray([[1, 8], [2, 1]], dtype=np.int64),
    )
    return probs, positions, cells


def test_encode_cache_reads_pipeline_layout(tmp_path):
    probs, positions, cells = _write_encode_run(tmp_path / "run")
    cache = EncodeCache(tmp_path / "run")
    # the single K > 1 element is found without being named
    assert cache.element == "O"
    assert cache.K == 3
    assert cache.frozen_elements == ["H"]
    assert cache.states.shape == (6, 4) and cache.states.dtype == np.int64
    assert np.array_equal(cache.states, np.argmax(probs, axis=-1))
    assert cache.positions.shape == (6, 4, 3)
    assert np.allclose(cache.positions, positions.reshape(6, 6, 3)[:, :4, :])
    assert cache.cell.shape == (6, 3, 3) and np.allclose(cache.cell, cells)
    assert np.allclose(cache.box_lengths, [10.0, 10.0, 10.0])


def test_encode_cache_missing_directory_names_what_it_wanted(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError) as exc:
        EncodeCache(empty)
    msg = str(exc.value)
    assert "encode_cache/*.npz" in msg and "probs__" in msg


def test_encode_cache_missing_run_directory(tmp_path):
    with pytest.raises(FileNotFoundError, match="does not exist"):
        EncodeCache(tmp_path / "nope")


def test_encode_cache_without_trajectory_still_gives_states(tmp_path):
    run = tmp_path / "labels_only"
    _write_encode_run(run)
    (run / ".cache_traj.npz").unlink()
    cache = EncodeCache(run)
    assert cache.states.shape == (6, 4)
    with pytest.raises(FileNotFoundError, match="trajectory cache"):
        cache.positions


def test_multiworker_parse_does_not_deadlock_after_torch_is_loaded(tmp_path):
    """The pool must not inherit a forked copy of a torch-bearing parent.

    Linux's default start method is fork, and forking a process that has
    imported torch deadlocks: the child inherits locks held by torch's thread
    pools at fork time. Encoding a trajectory does exactly that sequence -- load
    a model, then parse a dump -- so this pins the forkserver/spawn context.
    Before the fix this test hung indefinitely rather than failing.
    """
    import torch  # noqa: F401  -- the import is the point: it starts torch's threads

    torch.zeros(4).sum()                     # force lazy thread-pool init
    dump = tmp_path / "t.dump"
    _write_dump(dump, n_frames=12, n_atoms=4)
    got = parse_lammps_dump(dump, type_map={1: 13}, n_workers=2)
    assert got["positions"].shape == (12, 12)

    single = parse_lammps_dump(dump, type_map={1: 13}, n_workers=1)
    assert np.array_equal(got["positions"], single["positions"])
    assert np.array_equal(got["cells"], single["cells"])


def test_short_files_skip_the_pool_entirely(tmp_path):
    """Below the frame threshold the in-process path is chosen by default."""
    dump = tmp_path / "t.dump"
    _write_dump(dump, n_frames=10, n_atoms=3)
    out = parse_lammps_dump(dump, type_map={1: 13})
    assert out["positions"].shape[0] == 10


def test_a_link_pointed_at_another_file_does_not_keep_the_old_cache(tmp_path):
    """md/<system>/results/ holds links: the cache in cache_dir is keyed by the file
    the link reaches, so re-pointing the link at an OLDER file is a new cache."""
    cache_dir, results = tmp_path / "caches", tmp_path / "results"
    results.mkdir()
    _write_dump(tmp_path / "six.dump", n_frames=6)
    _write_dump(tmp_path / "four.dump", n_frames=4)
    for target, n in (("four.dump", 4), ("six.dump", 6)):
        link = results / "t.dump"
        if link.is_symlink():
            link.unlink()
        link.symlink_to(tmp_path / target)
        tl = load_xyz_trajectories(str(results), ["t.dump"], type_map={1: 3},
                                   cache_dir=str(cache_dir))[3]
        assert list(tl) == [n], target
