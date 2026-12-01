#!/usr/bin/env python
"""Build the committed smoke data (a trajectory slice and its encode-cache slice) from a full run.

The slice runs the entropy pipeline on a bare clone; it is too short for a converged number.

    python scripts/make_tiny_data.py \
        --dump   /path/to/hcp-AgI-NVT-400K.dump \
        --probs  /path/to/encode_<key>.npz \
        --frames 182 \
        --out    data/tiny/agi_hcp_400K
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from entrovamp.data import parse_lammps_dump

# AgI LAMMPS type -> Z (type 1 = Ag); a swapped map passes every shape check (216 + 216 atoms)
DEFAULT_TYPE_MAP = {1: 47, 2: 53}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dump", required=True, type=Path)
    ap.add_argument("--probs", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--frames", type=int, default=182)
    ap.add_argument("--type-map", default="1:47,2:53",
                    help="lammps_type:Z pairs, comma separated")
    args = ap.parse_args()

    type_map = {int(k): int(v) for k, v in
                (pair.split(":") for pair in args.type_map.split(","))}
    args.out.mkdir(parents=True, exist_ok=True)

    parsed = parse_lammps_dump(args.dump, type_map=type_map,
                              max_frames=args.frames, need_velocities=True)
    n = parsed["positions"].shape[0]
    n_atoms = len(parsed["atomic_numbers"])
    traj = args.out / "traj.npz"
    np.savez_compressed(
        traj,
        positions=parsed["positions"].reshape(n, n_atoms, 3).astype(np.float32),
        cells=parsed["cells"].astype(np.float32),
        atomic_numbers=parsed["atomic_numbers"],
        velocities=parsed["velocities"].astype(np.float32),
        timesteps=parsed["timesteps"],
    )
    print(f"{traj}: {n} frames x {n_atoms} atoms, {traj.stat().st_size / 1e6:.2f} MB")

    src = np.load(args.probs)
    out: dict[str, np.ndarray] = {}
    for key in src.files:
        arr = src[key]
        if key.startswith("probs__"):
            if arr.shape[0] < n:
                raise SystemExit(
                    f"{key} has {arr.shape[0]} frames, fewer than the {n} the "
                    f"trajectory slice holds -- the two would not line up")
            out[key] = arr[:n].astype(np.float32)
        elif key == "traj_lengths":
            out[key] = np.array([n], dtype=np.int64)
        else:
            out[key] = arr
    probs = args.out / "probs.npz"
    np.savez_compressed(probs, **out)
    shapes = ", ".join(f"{k}{out[k].shape}" for k in out if k.startswith("probs__"))
    print(f"{probs}: {shapes}, {probs.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
