#!/usr/bin/env python
"""Build an ideal alpha-AgI parent cell with 12 {110} I-planes along box-b.

An ideal (T=0) bcc-I cell in the orthorhombic setting A = [110], B = [-110],
C = [001] (a pure rotation of the cubic frame): repeats 4 x 6 x 4 give 384 I
atoms and 8 / 12 / 8-{200} planes along a / b / c. The data file writes an
explicit ``0.0 0.0 0.0 xy xz yz`` line, which ``fix npt tri`` needs. Every bcc
lattice point over a generous range is rotated into the box frame and kept if
inside the box; the atom count is asserted. Ag goes on a random subset of the
12 tetrahedral sites per cubic cell (permutations of (0, 1/2, 1/4) and
(0, 1/2, 3/4)), redrawn against a minimum Ag-Ag / Ag-I separation, 1:1 with I.

Run:
    OMP_NUM_THREADS=1 PYTHONPATH=. \
    <python> \
        build_agi_alpha12.py \
        --lattice-json <parent_audit.json> --seed 20260809 \
        --out <out>/agi_alpha768_l12_built.data
(``--a <value>`` is also accepted in place of ``--lattice-json``; see
``load_lattice_constant``.)
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np

MASS_AG = 107.8682
MASS_I = 126.90447
TYPE_AG = 1
TYPE_I = 2

# Rotation cubic-frame -> orthorhombic build frame: rows are the new
# orthonormal basis vectors e1=[110]/sqrt2 (-> box-a), e2=[-110]/sqrt2 (->
# box-b), e3=[001] (-> box-c). R is orthogonal (R R^T = I): a pure rotation.
_R = np.array([
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [0.0, 0.0, math.sqrt(2.0)],
]) / math.sqrt(2.0)

# The 12 bcc tetrahedral-site offsets, in fractional cubic-cell coordinates:
# all permutations of (0, 1/2, 1/4) and (0, 1/2, 3/4). Each is equidistant
# (0.559 a) from 2 corner + 2 body-centre lattice atoms.
TET_OFFSETS = np.array(sorted(set(
    itertools.permutations((0.0, 0.5, 0.25))) | set(
    itertools.permutations((0.0, 0.5, 0.75)))))
assert TET_OFFSETS.shape == (12, 3), TET_OFFSETS.shape


def load_lattice_constant(args):
    """Return (a_angstrom, provenance_str): an explicit --a with a stated reason,
    or a parent-audit JSON."""
    if args.a is not None:
        return args.a, f"--a {args.a} (explicit CLI override)"
    d = json.loads(Path(args.lattice_json).read_text())
    lattice = d.get("bravais_lattice")
    if lattice != "bcc":
        raise SystemExit(
            f"{args.lattice_json}: bravais_lattice={lattice!r}, expected 'bcc' "
            "-- refusing to build an alpha (bcc-I) cell from a non-bcc parent audit")
    a = float(d["a_measured_A"])
    return a, f"a_measured_A from {args.lattice_json} (bravais_lattice=bcc)"


def _lattice_points_in_box(a, n_a, n_b, n_c, offsets, box):
    """Generic: rotate cubic-frame points (cell origin + offset, in units of
    a) into the build frame and keep those inside [0, box). ``offsets`` is
    (n_offsets, 3) in fractional cubic-cell coordinates."""
    Lx, Ly, Lz = box
    margin = n_a + n_b + 4
    irange = np.arange(-margin, margin + 1)
    krange = np.arange(-2, n_c + 3)
    I, J, K = np.meshgrid(irange, irange, krange, indexing="ij")
    origins = np.stack([I, J, K], axis=-1).reshape(-1, 3).astype(float)
    cubic = (origins[:, None, :] + offsets[None, :, :]).reshape(-1, 3) * a
    rot = cubic @ _R.T
    tol = 1e-6
    mask = ((rot[:, 0] >= -tol) & (rot[:, 0] < Lx - tol)
            & (rot[:, 1] >= -tol) & (rot[:, 1] < Ly - tol)
            & (rot[:, 2] >= -tol) & (rot[:, 2] < Lz - tol))
    pts = rot[mask]
    pts = np.unique(np.round(pts, 6), axis=0)
    return pts


def build_i_frame(a, n_a, n_b, n_c):
    box = (n_a * a * math.sqrt(2.0), n_b * a * math.sqrt(2.0), n_c * a)
    corner_and_center = np.concatenate(
        [np.array([[0.0, 0.0, 0.0]]), np.array([[0.5, 0.5, 0.5]])], axis=0)
    pts = _lattice_points_in_box(a, n_a, n_b, n_c, corner_and_center, box)
    n_expect = n_a * n_b * n_c * 4
    if len(pts) != n_expect:
        raise SystemExit(
            f"I-frame generation produced {len(pts)} atoms, expected {n_expect} "
            f"(n_a={n_a} n_b={n_b} n_c={n_c}) -- margin/rounding bug")
    return pts, box


def build_tetrahedral_sites(a, n_a, n_b, n_c, box):
    return _lattice_points_in_box(a, n_a, n_b, n_c, TET_OFFSETS, box)


def _min_image_dist(p, others, box):
    box = np.asarray(box)
    d = others - p
    d -= box * np.round(d / box)
    return np.linalg.norm(d, axis=1)


def place_ag(tet_sites, i_pts, n_ag, box, min_dist, seed):
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(tet_sites))
    accepted = []
    n_rejected_i, n_rejected_ag = 0, 0
    for idx in order:
        if len(accepted) >= n_ag:
            break
        p = tet_sites[idx]
        if _min_image_dist(p, i_pts, box).min() < min_dist:
            n_rejected_i += 1
            continue
        if accepted:
            if _min_image_dist(p, np.array(accepted), box).min() < min_dist:
                n_rejected_ag += 1
                continue
        accepted.append(p)
    if len(accepted) < n_ag:
        raise SystemExit(
            f"placed only {len(accepted)}/{n_ag} Ag before exhausting "
            f"{len(tet_sites)} tetrahedral candidates (min_dist={min_dist} A "
            "too strict, or not enough candidate sites) -- "
            f"rejected {n_rejected_i} on Ag-I, {n_rejected_ag} on Ag-Ag")
    return np.array(accepted), n_rejected_i, n_rejected_ag


def min_pair_distance(pts, box):
    """Global minimum pairwise distance under minimum-image PBC. O(N^2); fine
    for the ~768-atom cells this builder produces."""
    box = np.asarray(box)
    best = np.inf
    n = len(pts)
    for i in range(n - 1):
        d = pts[i + 1:] - pts[i]
        d -= box * np.round(d / box)
        m = np.linalg.norm(d, axis=1).min()
        if m < best:
            best = m
    return float(best)


def write_lammps_data(path, box, ag_pts, i_pts, comment):
    lines = [comment, "", f"{len(ag_pts) + len(i_pts)} atoms", "2 atom types", ""]
    lines += [f"0.0 {box[0]:.10f} xlo xhi",
              f"0.0 {box[1]:.10f} ylo yhi",
              f"0.0 {box[2]:.10f} zlo zhi",
              f"{0.0:.10f} {0.0:.10f} {0.0:.10f} xy xz yz", ""]
    lines += ["Masses", "", f"1 {MASS_AG}   # Ag", f"2 {MASS_I}   # I", ""]
    lines += ["Atoms # atomic", ""]
    aid = 1
    for p in ag_pts:
        lines.append(f"{aid} {TYPE_AG} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
        aid += 1
    for p in i_pts:
        lines.append(f"{aid} {TYPE_I} {p[0]:.10f} {p[1]:.10f} {p[2]:.10f}")
        aid += 1
    Path(path).write_text("\n".join(lines) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--a", type=float,
                      help="I-sublattice bcc lattice constant, Angstrom (explicit override)")
    src.add_argument("--lattice-json",
                      help="Task 1 parent-audit JSON (agi_stacking_audit.py --parent --json ...); "
                           "a_measured_A is read from it")
    ap.add_argument("--n-a", type=int, default=4, help="repeats along box-a (8 {110} planes)")
    ap.add_argument("--n-b", type=int, default=6, help="repeats along box-b (12 {110} planes)")
    ap.add_argument("--n-c", type=int, default=4, help="repeats along box-c ([001], 8 {200} planes)")
    ap.add_argument("--min-dist", type=float, default=2.0,
                     help="minimum interatomic separation (A) for Ag placement, and for the final check")
    ap.add_argument("--seed", type=int, required=True, help="RNG seed for Ag placement (recorded in header)")
    ap.add_argument("--out", required=True, help="output LAMMPS data file path")
    a_args = ap.parse_args(argv)

    a, provenance = load_lattice_constant(a_args)
    i_pts, box = build_i_frame(a, a_args.n_a, a_args.n_b, a_args.n_c)
    tet_sites = build_tetrahedral_sites(a, a_args.n_a, a_args.n_b, a_args.n_c, box)
    n_ag = len(i_pts)  # 1:1 Ag:I stoichiometry
    ag_pts, n_rej_i, n_rej_ag = place_ag(tet_sites, i_pts, n_ag, box, a_args.min_dist, a_args.seed)

    print(f"lattice constant a = {a:.4f} A  ({provenance})")
    print(f"box = {box[0]:.4f} x {box[1]:.4f} x {box[2]:.4f} A  "
          f"(n_a={a_args.n_a} n_b={a_args.n_b} n_c={a_args.n_c})")
    print(f"I atoms: {len(i_pts)}  (expect {a_args.n_a * a_args.n_b * a_args.n_c * 4})")
    print(f"tetrahedral candidate sites: {len(tet_sites)}")
    print(f"Ag placed: {len(ag_pts)}  (seed={a_args.seed}, "
          f"rejected {n_rej_i} on Ag-I dist, {n_rej_ag} on Ag-Ag dist)")

    all_pts = np.concatenate([ag_pts, i_pts], axis=0)
    dmin = min_pair_distance(all_pts, box)
    print(f"global minimum interatomic distance (PBC, all species): {dmin:.4f} A "
          f"(guard threshold {a_args.min_dist} A)")
    if dmin < a_args.min_dist - 1e-9:
        raise SystemExit(f"FAIL: minimum distance {dmin:.4f} A < guard {a_args.min_dist} A")

    comment = (
        f"# AgI alpha 12-{{110}}-layer built parent -- built by build_agi_alpha12.py; "
        f"a={a:.4f} A ({provenance}); seed={a_args.seed}; "
        f"n_a={a_args.n_a} n_b={a_args.n_b} n_c={a_args.n_c} "
        f"(box-a 8 x box-b 12 {{110}} planes, box-c [001] 8 {{200}} planes); "
        f"{len(ag_pts)} Ag on random tetrahedral I-frame interstitials "
        f"(min-sep {a_args.min_dist} A, reject-and-redraw); types 1=Ag 2=I")
    write_lammps_data(a_args.out, box, ag_pts, i_pts, comment)
    print(f"\nwrote {a_args.out}  ({len(ag_pts) + len(i_pts)} atoms)")


if __name__ == "__main__":
    main()
