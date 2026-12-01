# Ported from the authors' research code.
# Imports rewritten to `entrovamp`; every assertion is the original. This file
# guards the model half of the port -- `radius_graph_pbc` must keep using the
# PER-SAMPLE box -- and rides along on the data half, which a sibling task owns.
"""Regression tests: per-frame simulation cells survive the whole data path.

The new Li3PS4 training set is NPT, so the simulation cell changes every
frame (unlike the previously-trained NVT data, which has one fixed cell for
the whole trajectory). This file proves -- and locks against regression --
that the per-frame cell recorded in the raw LAMMPS dump reaches the graph
builder unmodified, through every hop:

    LAMMPS dump (varying box)
        -> load_xyz_trajectories()            cells: (n_frames, 3, 3)
        -> .npz cache                         round-trips per-frame cells
        -> TimeLaggedDataset.__getitem__      yields (cell_t, cell_tlag)
        -> radius_graph_pbc(pos, cutoff, box) box actually changes edges

`datamodule.py` additionally computes ``box_mean``, documented as
diagnostic-only. If a future change wires that single averaged cell into
the model path instead of the per-frame ``cell_t``/``cell_tlag``, the tests
below must fail -- each one checks concrete per-frame values, not just
shapes, and several frames/samples deliberately use *different* box sizes
so that a shared/mean cell produces a detectably wrong answer.
"""

import os

import numpy as np
import pytest
import torch

from entrovamp.models import radius_graph_pbc

# `entrovamp.data` lands in a sibling task of the same phase. Only tests 1-3
# need it; test 4 is the one this file shares with the model port, so a missing
# loader must skip the loader tests and NOT take the graph test down with it --
# which a module-level `importorskip` would do.
try:
    from entrovamp.data.dataset import TimeLaggedDataset, load_xyz_trajectories
    _NO_DATA = None
except ImportError as exc:                                  # pragma: no cover
    TimeLaggedDataset = load_xyz_trajectories = None
    _NO_DATA = f"entrovamp.data.dataset not importable yet: {exc}"

needs_data = pytest.mark.skipif(_NO_DATA is not None, reason=_NO_DATA or "")

# LAMMPS type -> atomic number for Li3PS4, as used by configs/systems.py
# (`'type_map': {1: 3, 2: 15, 3: 16}` for Li, P, S).
_TYPE_MAP = {1: 3, 2: 15, 3: 16}

# Per-frame orthogonal box bounds (xlo, xhi, ylo, yhi, zlo, zhi), deliberately
# different in every frame (NPT-like): edge lengths (lx, ly, lz) below.
_BOXES = [
    (0.0, 10.0, 0.0, 10.0, 0.0, 10.0),   # frame 0: 10 x 10 x 10
    (0.0, 12.0, 0.0, 10.0, 0.0, 10.0),   # frame 1: 12 x 10 x 10
    (0.0, 8.0,  0.0, 11.0, 0.0, 9.0),    # frame 2:  8 x 11 x  9
]

# 4 atoms: 2 Li (type 1), 1 P (type 2), 1 S (type 3). Positions are fixed
# across frames (only the box changes) -- irrelevant to this test, they just
# need to sit inside every frame's box.
_ATOMS = [
    (1, 1, 1.0, 1.0, 1.0),
    (2, 1, 2.0, 2.0, 2.0),
    (3, 2, 3.0, 3.0, 3.0),
    (4, 3, 4.0, 4.0, 4.0),
]


def _write_lammps_dump(path, boxes, atoms=_ATOMS):
    """Write a synthetic LAMMPS text dump with one frame per entry of `boxes`.

    Columns are exactly `id type xu yu zu vx vy vz`, matching the real LPS
    dumps. Boxes are orthogonal (no tilt line), one `ITEM: BOX BOUNDS pp pp
    pp` block per frame.
    """
    lines = []
    for step, (xlo, xhi, ylo, yhi, zlo, zhi) in enumerate(boxes):
        lines.append("ITEM: TIMESTEP")
        lines.append(str(step))
        lines.append("ITEM: NUMBER OF ATOMS")
        lines.append(str(len(atoms)))
        lines.append("ITEM: BOX BOUNDS pp pp pp")
        lines.append(f"{xlo} {xhi}")
        lines.append(f"{ylo} {yhi}")
        lines.append(f"{zlo} {zhi}")
        lines.append("ITEM: ATOMS id type xu yu zu vx vy vz")
        for (aid, atype, x, y, z) in atoms:
            lines.append(f"{aid} {atype} {x} {y} {z} 0.0 0.0 0.0")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _expected_cells(boxes):
    """diag(lx, ly, lz) per frame from the (lo, hi) bounds written to the dump."""
    out = np.zeros((len(boxes), 3, 3), dtype=np.float32)
    for i, (xlo, xhi, ylo, yhi, zlo, zhi) in enumerate(boxes):
        out[i] = np.diag([xhi - xlo, yhi - ylo, zhi - zlo]).astype(np.float32)
    return out


# ---------------------------------------------------------------------------
# 1. load_xyz_trajectories: per-frame cells differ and match the dump's
#    written box bounds exactly.
# ---------------------------------------------------------------------------

@needs_data
def test_load_xyz_trajectories_returns_varying_per_frame_cells(tmp_path):
    dump_path = tmp_path / "traj.dump"
    _write_lammps_dump(dump_path, _BOXES)

    positions, atomic_numbers, cells, traj_lengths = load_xyz_trajectories(
        str(tmp_path), "traj.dump", type_map=_TYPE_MAP, use_cache=False,
    )

    assert traj_lengths == [3]
    assert cells.shape == (3, 3, 3)

    expected = _expected_cells(_BOXES)
    np.testing.assert_allclose(cells, expected, atol=1e-5)

    # The three frames must be pairwise distinct (this is the NPT case, not
    # a fixed NVT cell) -- guards against a future change collapsing them
    # into one shared/averaged cell.
    assert not np.allclose(cells[0], cells[1])
    assert not np.allclose(cells[1], cells[2])
    assert not np.allclose(cells[0], cells[2])

    # atomic numbers, sorted by LAMMPS id: ids 1,2 are type 1 (Li=3),
    # id 3 is type 2 (P=15), id 4 is type 3 (S=16).
    assert atomic_numbers.tolist() == [3, 3, 15, 16]


# ---------------------------------------------------------------------------
# 2. .npz cache round-trips the per-frame cells (not just re-parses the file
#    every time -- proven by corrupting the source file after caching and
#    confirming the *original* per-frame cells still come back).
# ---------------------------------------------------------------------------

@needs_data
def test_cache_round_trips_per_frame_cells(tmp_path):
    dump_path = tmp_path / "traj.dump"
    _write_lammps_dump(dump_path, _BOXES)

    _, _, cells_first, _ = load_xyz_trajectories(
        str(tmp_path), "traj.dump", type_map=_TYPE_MAP, use_cache=True,
    )
    cache_path = tmp_path / ".cache_traj.npz"
    assert cache_path.exists(), "expected load_xyz_trajectories to write a cache file"
    cache_mtime = os.path.getmtime(cache_path)

    # Overwrite the source dump with garbage that would raise if re-parsed,
    # but backdate it so the cache-validity check (cache mtime >= source
    # mtime) still considers the cache valid. If the code path silently
    # re-parsed instead of using the cache, this call would raise.
    dump_path.write_text("not a lammps dump\n")
    os.utime(dump_path, (cache_mtime - 100, cache_mtime - 100))

    _, _, cells_second, _ = load_xyz_trajectories(
        str(tmp_path), "traj.dump", type_map=_TYPE_MAP, use_cache=True,
    )

    np.testing.assert_array_equal(cells_first, cells_second)
    expected = _expected_cells(_BOXES)
    np.testing.assert_allclose(cells_second, expected, atol=1e-5)
    # Same distinctness check as test 1 -- the cached array must still carry
    # per-frame variation, not a collapsed/mean cell.
    assert not np.allclose(cells_second[0], cells_second[1])


# ---------------------------------------------------------------------------
# 3. TimeLaggedDataset yields cell_t / cell_tlag matching frames t and
#    t+lag respectively -- not a shared cell, not swapped.
# ---------------------------------------------------------------------------

@needs_data
def test_timelagged_dataset_cells_match_frame_t_and_tlag_not_swapped():
    n_frames = 5
    n_atoms = 2
    lag = 2

    # Trivial per-atom data; only used to size things and isn't itself under
    # test here (positions are covered by the existing dataset code, not
    # this cell-plumbing test).
    data = np.zeros((n_frames, n_atoms * 3), dtype=np.float32)

    # Distinct diagonal cell per frame, constructed so the frame index can
    # be recovered arithmetically from the cell itself. Uses i**2 (not a
    # plain arithmetic progression) so that no single frame's value can
    # coincidentally equal the mean over all frames -- which would make the
    # "not the mean cell" assertion below vacuously pass:
    #   cell[i] = diag(100+i^2, 200+i^2, 300+i^2)
    #   -> values 100,101,104,109,116; mean=106, matches no single frame.
    cells = np.zeros((n_frames, 3, 3), dtype=np.float32)
    for i in range(n_frames):
        cells[i] = np.diag([100.0 + i ** 2, 200.0 + i ** 2, 300.0 + i ** 2])

    ds = TimeLaggedDataset(data, traj_lengths=[n_frames], lag=lag, boxes=cells)

    # n_valid = n_frames - lag = 3 pairs: (0,2), (1,3), (2,4)
    assert len(ds) == 3

    for idx in range(len(ds)):
        i_t, i_tlag = ds.pairs[idx]
        assert i_tlag - i_t == lag

        x_t, x_tlag, traj_id, cell_t, cell_tlag = ds[idx]

        # Recover the encoded frame index from each returned cell and check
        # it against the pair the dataset itself recorded.
        frame_from_cell_t = round(float(cell_t[0, 0]) - 100.0)
        frame_from_cell_tlag = round(float(cell_tlag[0, 0]) - 100.0)
        assert frame_from_cell_t == i_t ** 2
        assert frame_from_cell_tlag == i_tlag ** 2

        # Exact value match against the source array at those indices --
        # not swapped, not a mean.
        torch.testing.assert_close(cell_t, torch.from_numpy(cells[i_t]))
        torch.testing.assert_close(cell_tlag, torch.from_numpy(cells[i_tlag]))

        # cell_t must NOT equal cell_tlag (they're `lag` frames apart with
        # deliberately distinct boxes), and neither may equal the mean cell
        # across the whole trajectory (guards a `box_mean` regression).
        assert not torch.allclose(cell_t, cell_tlag)
        box_mean = torch.from_numpy(cells.mean(axis=0))
        assert not torch.allclose(cell_t, box_mean)
        assert not torch.allclose(cell_tlag, box_mean)


# ---------------------------------------------------------------------------
# 4. radius_graph_pbc actually uses the per-sample box: identical positions
#    under two different box sizes must produce different edge sets.
# ---------------------------------------------------------------------------

def test_radius_graph_pbc_uses_per_sample_box_not_shared():
    # Two atoms, same Cartesian positions in both batch samples:
    #   atom 0 at x=0, atom 1 at x=7 (y=z=0 for both).
    # Raw (unwrapped) separation along x is 7.0 in both samples.
    #
    # cutoff = 5.0
    #
    # Sample 0: small cubic box, L=10 (half-box = 5).
    #   frac_x = 7/10 = 0.7 -> frac - round(frac) = 0.7 - 1 = -0.3
    #   minimum-image dx = -0.3 * 10 = -3.0  -> distance 3.0 < cutoff -> EDGE
    #
    # Sample 1: large cubic box, L=20 (half-box = 10).
    #   frac_x = 7/20 = 0.35 -> round(0.35) = 0 -> frac unchanged
    #   minimum-image dx = 7.0 -> distance 7.0 > cutoff -> NO EDGE
    #
    # Same positions, same cutoff, only the box differs -- so if
    # radius_graph_pbc used one shared/mean box instead of box[b] per
    # sample, both samples would get the same edge set. They must not.
    cutoff = 5.0
    pos = torch.tensor(
        [
            [[0.0, 0.0, 0.0], [7.0, 0.0, 0.0]],   # sample 0
            [[0.0, 0.0, 0.0], [7.0, 0.0, 0.0]],   # sample 1 (identical positions)
        ],
        dtype=torch.float32,
    )
    box_small = torch.eye(3, dtype=torch.float32) * 10.0
    box_large = torch.eye(3, dtype=torch.float32) * 20.0
    box = torch.stack([box_small, box_large], dim=0)  # (2, 3, 3)

    edge_index, edge_dvec, edge_dist = radius_graph_pbc(pos, cutoff, box=box)

    N = pos.shape[1]  # nodes per sample, for recovering (batch, local) index
    batch_of = edge_index[0] // N  # row index -> which sample it belongs to

    sample0_edges = (batch_of == 0).sum().item()
    sample1_edges = (batch_of == 1).sum().item()

    # Sample 0 (small box): the 0<->1 pair is within cutoff under minimum
    # image -> both directed edges (0->1) and (1->0) exist.
    assert sample0_edges == 2, (
        f"expected 2 directed edges in sample 0 (small box), got {sample0_edges}"
    )
    # Sample 1 (large box): same positions, but minimum image keeps the raw
    # 7.0 separation (no wrap needed) -> beyond cutoff -> no edges.
    assert sample1_edges == 0, (
        f"expected 0 edges in sample 1 (large box), got {sample1_edges}"
    )

    # The one surviving edge distance in sample 0 must match the hand
    # computation above (3.0), not the raw 7.0 separation.
    sample0_dists = edge_dist[batch_of == 0]
    assert torch.allclose(sample0_dists, torch.full_like(sample0_dists, 3.0), atol=1e-5)


if __name__ == "__main__":
    import sys
    raise SystemExit(pytest.main([__file__, "-v"] + sys.argv[1:]))
