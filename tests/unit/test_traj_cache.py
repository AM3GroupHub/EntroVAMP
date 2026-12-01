"""Direct coverage for ``entrovamp.data.traj_cache.write_traj_npz``.

Public API (``entrovamp.data.__all__``) that the other tests exercise through a
single-dump phase. Two paths were therefore never run
directly: multi-chunk concatenation (order and total frame count have to
survive a cache written from several dump files) and the ``ValueError`` guard
that refuses to concatenate chunks that do not hold the same atoms. Both are
covered here with small synthetic dumps -- nothing large, no real trajectory.
"""
import numpy as np
import pytest

from entrovamp.data import write_traj_npz


def _write_dump(path, n_frames, n_atoms, *, start_timestep=0, atom_types=None):
    """A minimal orthorhombic LAMMPS text dump, one dump file per chunk.

    Positions encode both the frame and the atom index (x = atom + 0.1 *
    global_frame_index via the timestep) so a concatenation test can tell
    order and count apart from silent duplication or truncation.
    """
    types = atom_types or [1] * n_atoms
    lines = []
    for i in range(n_frames):
        step = start_timestep + i
        lines += ["ITEM: TIMESTEP", str(step),
                  "ITEM: NUMBER OF ATOMS", str(n_atoms),
                  "ITEM: BOX BOUNDS pp pp pp", "0 10", "0 10", "0 10",
                  "ITEM: ATOMS id type xu yu zu"]
        for a in range(n_atoms):
            lines.append(f"{a + 1} {types[a]} {a + 0.1 * step:.3f} 0.0 0.0")
    with open(path, "w") as fh:
        fh.write("\n".join(lines) + "\n")


def test_multi_chunk_concatenation_preserves_order_and_frame_count(tmp_path):
    """Three chunks, 2+3+1 frames, concatenated in the order given.

    The guard against reading a subset of chunks (misaligned geometry with no
    error at all) only matters if the happy path actually stitches every
    chunk together, in order, with none dropped or duplicated.
    """
    d0 = tmp_path / "a.dump"
    d1 = tmp_path / "b.dump"
    d2 = tmp_path / "c.dump"
    _write_dump(d0, n_frames=2, n_atoms=3, start_timestep=0)
    _write_dump(d1, n_frames=3, n_atoms=3, start_timestep=2)
    _write_dump(d2, n_frames=1, n_atoms=3, start_timestep=5)

    target = tmp_path / "traj.npz"
    out = write_traj_npz([d0, d1, d2], target, type_map={1: 8})
    assert out == target

    data = np.load(target)
    n_frames = 2 + 3 + 1
    assert data["positions"].shape == (n_frames, 3, 3)
    assert data["cells"].shape == (n_frames, 3, 3)
    assert list(data["timesteps"]) == [0, 1, 2, 3, 4, 5]
    # atom a's x coordinate is a + 0.1 * global timestep, in chunk order
    for frame, step in enumerate(range(6)):
        expected = [a + 0.1 * step for a in range(3)]
        assert data["positions"][frame][:, 0] == pytest.approx(expected)


def test_mismatched_chunks_raise_value_error_not_one_trajectory(tmp_path):
    """Chunks that hold different atoms are not one trajectory.

    This is the silent-failure guard the module docstring calls out: reading
    a subset of chunks, or chunks from different runs, must fail loudly
    rather than let geometry and labels misalign with no error at all.
    """
    d0 = tmp_path / "a.dump"
    d1 = tmp_path / "b.dump"
    _write_dump(d0, n_frames=2, n_atoms=3, start_timestep=0)
    _write_dump(d1, n_frames=2, n_atoms=4, start_timestep=2)  # different atom count

    with pytest.raises(ValueError, match="not one trajectory"):
        write_traj_npz([d0, d1], tmp_path / "traj.npz", type_map={1: 8})


def test_mismatched_atomic_numbers_same_count_also_raises(tmp_path):
    """Same atom count, different species -- still not one trajectory."""
    d0 = tmp_path / "a.dump"
    d1 = tmp_path / "b.dump"
    _write_dump(d0, n_frames=2, n_atoms=3, start_timestep=0, atom_types=[1, 1, 1])
    _write_dump(d1, n_frames=2, n_atoms=3, start_timestep=2, atom_types=[1, 1, 2])

    with pytest.raises(ValueError, match="not one trajectory"):
        write_traj_npz([d0, d1], tmp_path / "traj.npz",
                        type_map={1: 8, 2: 16})


def test_no_dumps_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="no dump files"):
        write_traj_npz([], tmp_path / "traj.npz", type_map={1: 8})


def test_missing_dump_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="do not exist"):
        write_traj_npz([tmp_path / "nope.dump"], tmp_path / "traj.npz",
                        type_map={1: 8})


def test_existing_target_is_reused_without_reparsing(tmp_path):
    """A target that already exists is returned unchanged unless overwrite=True
    -- these caches are gigabytes and reuse is the reason this function exists."""
    d0 = tmp_path / "a.dump"
    _write_dump(d0, n_frames=2, n_atoms=2, start_timestep=0)
    target = tmp_path / "traj.npz"
    write_traj_npz([d0], target, type_map={1: 8})

    # Sabotage the source dump; if the target were reparsed this would show up.
    d0.write_text("not a valid dump")
    out = write_traj_npz([d0], target, type_map={1: 8})
    assert out == target
    data = np.load(target)
    assert data["positions"].shape[0] == 2
