#!/usr/bin/env python
"""Build four ideal (T=0) AgI reference cells.

    key            phase                      cell                                atoms
    alpha512       alpha Im-3m                 bcc-I, random Ag interstitials       256 Ag + 256 I
    hcp432         beta  P6_3mc wurtzite        6x6x3 conventional wurtzite          216 Ag + 216 I
    cubic512       gamma F-43m zincblende       4x4x4 conventional zincblende        256 Ag + 256 I
    alpha864_l12   alpha Im-3m, dual-12         <110>/<110>/[001] orthorhombic       432 Ag + 432 I
                                                 setting, n=6/6/3 -- BOTH in-plane
                                                 axes carry 12 {110} I-planes

Pure crystallography from the experimental lattice constants (alpha a = 5.07 A;
beta a = 4.599 A, c = 7.524 A; gamma a = 6.499 A). alpha512 (n = 4/4/4) and
alpha864_l12 (n = 6/6/3) reuse build_agi_alpha12.py's bcc-I enumeration,
tetrahedral sites and Ag placement, imported. hcp432 uses the LAMMPS triclinic
convention a1 = (a, 0, 0), a2 = (-a/2, a*sqrt(3)/2, 0), a3 = (0, 0, c), with its
own general-tilt writer and min-image distance, also used for cubic512.

Self-test on every run: the atom counts, the minimum interatomic distance
(>= MIN_DIST) and, for alpha864_l12, 12/12 {110} planes along both in-plane axes.

Run (the helper module is imported as stage1_graphvamp_cv.analysis.build_agi_alpha12):
    OMP_NUM_THREADS=1 PYTHONPATH=. \
    <python> \
        build_agi_stage2_cells.py \
        --seed 20260814 \
        --out-dir <out-dir>
"""
import argparse
import math
from pathlib import Path

import numpy as np

from stage1_graphvamp_cv.analysis.build_agi_alpha12 import (
    MASS_AG, MASS_I, TYPE_AG, TYPE_I,
    build_i_frame, build_tetrahedral_sites, place_ag,
)

# ---- experimental lattice-constant starting guesses
A_ALPHA = 5.07                     # Im-3m, bcc-I
A_BETA, C_BETA = 4.599, 7.524      # P6_3mc wurtzite
A_GAMMA = 6.499                    # F-43m zincblende
U_WURTZITE = 3.0 / 8.0             # ideal wurtzite internal parameter

MIN_DIST = 2.0                     # A; same guard build_agi_alpha12 uses
DEFAULT_SEED = 20260814


# --------------------------------------------------------------- shared I/O
def write_lammps_data(path, lx, ly, lz, xy, xz, yz, ag_pts, i_pts, comment):
    """LAMMPS ``atomic`` data file, general triclinic tilt. Same field layout
    as build_agi_alpha12.write_lammps_data (including the zero-tilt ``xy xz
    yz`` line ALWAYS present -- ``fix npt tri`` refuses a data file without
    it), generalised to a non-zero tilt for hcp432."""
    lines = [comment, "", f"{len(ag_pts) + len(i_pts)} atoms", "2 atom types", ""]
    lines += [f"0.0 {lx:.10f} xlo xhi",
              f"0.0 {ly:.10f} ylo yhi",
              f"0.0 {lz:.10f} zlo zhi",
              f"{xy:.10f} {xz:.10f} {yz:.10f} xy xz yz", ""]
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


def min_pair_distance(pts, lx, ly, lz, xy, xz, yz):
    """Global minimum pairwise distance under minimum-image PBC for a
    general (possibly tilted) triclinic cell. O(N^2); fine for the <= 864
    atom cells this builder produces. build_agi_alpha12.min_pair_distance
    assumes an axis-aligned rectangular box and is NOT valid for hcp432's
    xy-tilted cell, hence this separate implementation (used for all four
    products here so there is one distance definition, not two)."""
    h = np.array([[lx, xy, xz], [0.0, ly, yz], [0.0, 0.0, lz]])
    hinv = np.linalg.inv(h)
    frac = (hinv @ pts.T).T
    best = np.inf
    n = len(pts)
    for i in range(n - 1):
        df = frac[i + 1:] - frac[i]
        df -= np.round(df)
        d = (h @ df.T).T
        m = np.linalg.norm(d, axis=1).min()
        if m < best:
            best = m
    return float(best)


# ---------------------------------------------------------------- alpha (bcc)
def build_alpha(a, n_a, n_b, n_c, seed, min_dist=MIN_DIST):
    """alpha Im-3m: I bcc frame (build_agi_alpha12.build_i_frame) + random Ag
    on tetrahedral interstitials (build_agi_alpha12.build_tetrahedral_sites /
    place_ag), 1:1 Ag:I stoichiometry. Returns (ag_pts, i_pts, box3,
    diag_dict); box3 = (Lx, Ly, Lz), tilt is exactly zero (a pure rotation of
    the cubic frame, per build_agi_alpha12's module docstring)."""
    i_pts, box = build_i_frame(a, n_a, n_b, n_c)
    tet_sites = build_tetrahedral_sites(a, n_a, n_b, n_c, box)
    n_ag = len(i_pts)
    ag_pts, n_rej_i, n_rej_ag = place_ag(tet_sites, i_pts, n_ag, box, min_dist, seed)
    return ag_pts, i_pts, box, dict(
        n_rej_i=n_rej_i, n_rej_ag=n_rej_ag, tet_candidates=len(tet_sites))


# ------------------------------------------------------------- beta (wurtzite)
def build_beta(a, c, n1, n2, n3, u=U_WURTZITE):
    """beta P6_3mc wurtzite, ordered Wyckoff 2b positions:
        I  at (1/3, 2/3, 0)   and (2/3, 1/3, 1/2)
        Ag at (1/3, 2/3, u)   and (2/3, 1/3, 1/2 + u),  u = 3/8 (ideal)
    hexagonal-to-orthogonal LAMMPS triclinic convention: a1 = (a, 0, 0),
    a2 = (-a/2, a*sqrt(3)/2, 0) (xy tilt), a3 = (0, 0, c) (xz = yz = 0).
    Deterministic, no RNG."""
    i_frac = np.array([[1.0 / 3, 2.0 / 3, 0.0], [2.0 / 3, 1.0 / 3, 0.5]])
    ag_frac = np.array([[1.0 / 3, 2.0 / 3, u], [2.0 / 3, 1.0 / 3, 0.5 + u]])
    a1 = np.array([a, 0.0, 0.0])
    a2 = np.array([-a / 2.0, a * math.sqrt(3.0) / 2.0, 0.0])
    a3 = np.array([0.0, 0.0, c])

    def tile(frac_basis):
        pts = [(i + fx) * a1 + (j + fy) * a2 + (k + fz) * a3
               for i in range(n1) for j in range(n2) for k in range(n3)
               for fx, fy, fz in frac_basis]
        return np.array(pts)

    i_pts, ag_pts = tile(i_frac), tile(ag_frac)
    lx, ly, lz = n1 * a, n2 * a * math.sqrt(3.0) / 2.0, n3 * c
    xy, xz, yz = n2 * (-a / 2.0), 0.0, 0.0
    return ag_pts, i_pts, (lx, ly, lz, xy, xz, yz)


# ------------------------------------------------------------ gamma (zincblende)
def build_gamma(a, n):
    """gamma F-43m zincblende, ordered Wyckoff positions:
        I  (4a) at the 4 fcc sites  (0,0,0), (0,1/2,1/2), (1/2,0,1/2), (1/2,1/2,0)
        Ag (4c) at those + (1/4, 1/4, 1/4)
    Plain cubic box (xy = xz = yz = 0). Deterministic, no RNG."""
    i_frac = np.array([[0.0, 0.0, 0.0], [0.0, 0.5, 0.5],
                        [0.5, 0.0, 0.5], [0.5, 0.5, 0.0]])
    ag_frac = i_frac + np.array([0.25, 0.25, 0.25])

    def tile(frac_basis):
        pts = [np.array([(i + fx) * a, (j + fy) * a, (k + fz) * a])
               for i in range(n) for j in range(n) for k in range(n)
               for fx, fy, fz in frac_basis]
        return np.array(pts)

    i_pts, ag_pts = tile(i_frac), tile(ag_frac)
    lx = ly = lz = n * a
    return ag_pts, i_pts, (lx, ly, lz, 0.0, 0.0, 0.0)


# ------------------------------------------------------------------- self-test
def _check_counts(key, ag_pts, i_pts, n_ag_expect, n_i_expect):
    ok = len(ag_pts) == n_ag_expect and len(i_pts) == n_i_expect
    print(f"  [{key}] atoms: {len(ag_pts)} Ag + {len(i_pts)} I "
          f"(expect {n_ag_expect} Ag + {n_i_expect} I) -- "
          f"{'OK' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"{key}: atom count mismatch")


def _check_min_dist(key, ag_pts, i_pts, lx, ly, lz, xy, xz, yz, min_dist=MIN_DIST):
    all_pts = np.concatenate([ag_pts, i_pts], axis=0)
    dmin = min_pair_distance(all_pts, lx, ly, lz, xy, xz, yz)
    ok = dmin >= min_dist - 1e-9
    print(f"  [{key}] global minimum interatomic distance (PBC): {dmin:.4f} A "
          f"(guard {min_dist} A) -- {'OK' if ok else 'FAIL'}")
    if not ok:
        raise SystemExit(f"{key}: minimum distance {dmin:.4f} A < guard {min_dist} A")
    return dmin


def _check_alpha864_planes(path):
    """Read back the just-written alpha864_l12 file and confirm 12/12 {110}
    planes along BOTH in-plane box axes, via the audit tool's own parent
    mode (not recomputed here by hand) -- the actual acceptance criterion."""
    from stage1_graphvamp_cv.analysis.agi_stacking_audit import (
        read_data_frame, parent_audit)
    cell, _ids, types, coords = read_data_frame(path)
    res = parent_audit(cell, types, coords, atom_type=TYPE_I)
    by_kind = {}
    for r in res["axis_table"]:
        if r["kind"] == "box-a" or r["kind"] == "box-b":
            by_kind[r["kind"]] = r["n110_planes"]
    print(f"  [alpha864_l12] parent audit: bravais_lattice={res['bravais_lattice']}  "
          f"a_measured={res['a_measured_A']:.4f} A")
    print(f"  [alpha864_l12] {{110}} planes: box-a={by_kind.get('box-a')}  "
          f"box-b={by_kind.get('box-b')}  (expect ~12/12)")
    for kind, n110 in by_kind.items():
        if abs(n110 - 12.0) > 0.05:
            raise SystemExit(
                f"alpha864_l12: {kind} has {n110} {{110}} planes, expected ~12 "
                "-- dual-12 construction failed")
    return by_kind


# --------------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED,
                     help="RNG seed for Ag placement on the alpha products (recorded in header)")
    ap.add_argument("--out-dir", default="cells",
                     help="output directory for agi_st2_<key>_built.data files")
    ap.add_argument("--min-dist", type=float, default=MIN_DIST,
                     help="minimum interatomic separation guard, A")
    a = ap.parse_args(argv)

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("=== AgI stage-2 pre-check cell builder (Task 2) ===")
    print(f"seed={a.seed}  min_dist={a.min_dist} A  out_dir={out_dir}")

    # ---- alpha512: bcc-I, n_a=n_b=n_c=4 -> 8/8/8 planes, 256 I / 256 Ag
    ag, i_, box, diag = build_alpha(A_ALPHA, 4, 4, 4, a.seed, a.min_dist)
    _check_counts("alpha512", ag, i_, 256, 256)
    dmin = _check_min_dist("alpha512", ag, i_, box[0], box[1], box[2], 0.0, 0.0, 0.0, a.min_dist)
    comment = (
        f"# AgI alpha512 (Im-3m, bcc-I) -- built by build_agi_stage2_cells.py; "
        f"a={A_ALPHA} A (experimental starting guess); seed={a.seed}; "
        f"n_a=4 n_b=4 n_c=4 (box-a 8, box-b 8 {{110}} planes, box-c [001] 8 {{200}} planes); "
        f"{len(ag)} Ag on random tetrahedral I-frame interstitials "
        f"(min-sep {a.min_dist} A, reject-and-redraw, rejected {diag['n_rej_i']} on Ag-I / "
        f"{diag['n_rej_ag']} on Ag-Ag); types 1=Ag 2=I; min interatomic distance {dmin:.4f} A")
    p_alpha512 = out_dir / "agi_st2_alpha512_built.data"
    write_lammps_data(p_alpha512, box[0], box[1], box[2], 0.0, 0.0, 0.0, ag, i_, comment)
    print(f"  wrote {p_alpha512}  ({len(ag) + len(i_)} atoms)")

    # ---- hcp432: wurtzite, 6x6x3, 216 AgI
    ag, i_, cell6 = build_beta(A_BETA, C_BETA, 6, 6, 3)
    _check_counts("hcp432", ag, i_, 216, 216)
    dmin = _check_min_dist("hcp432", ag, i_, *cell6, min_dist=a.min_dist)
    comment = (
        f"# AgI hcp432 (beta P6_3mc wurtzite) -- built by build_agi_stage2_cells.py; "
        f"a={A_BETA} A c={C_BETA} A (experimental starting guess); u={U_WURTZITE} (ideal); "
        f"6x6x3 conventional cells, ordered Wyckoff 2b (deterministic, no RNG); "
        f"hexagonal-to-orthogonal LAMMPS triclinic convention (xy tilt, xz=yz=0); "
        f"types 1=Ag 2=I; min interatomic distance {dmin:.4f} A")
    p_hcp432 = out_dir / "agi_st2_hcp432_built.data"
    write_lammps_data(p_hcp432, *cell6, ag, i_, comment)
    print(f"  wrote {p_hcp432}  ({len(ag) + len(i_)} atoms)")

    # ---- cubic512: zincblende, 4x4x4, 256 AgI
    ag, i_, cell3 = build_gamma(A_GAMMA, 4)
    _check_counts("cubic512", ag, i_, 256, 256)
    dmin = _check_min_dist("cubic512", ag, i_, *cell3, min_dist=a.min_dist)
    comment = (
        f"# AgI cubic512 (gamma F-43m zincblende) -- built by build_agi_stage2_cells.py; "
        f"a={A_GAMMA} A (experimental starting guess); 4x4x4 conventional cells, "
        f"ordered Wyckoff 4a (I, fcc) + 4c (Ag, +1/4 1/4 1/4) (deterministic, no RNG); "
        f"plain cubic box (no tilt); types 1=Ag 2=I; min interatomic distance {dmin:.4f} A")
    p_cubic512 = out_dir / "agi_st2_cubic512_built.data"
    write_lammps_data(p_cubic512, *cell3, ag, i_, comment)
    print(f"  wrote {p_cubic512}  ({len(ag) + len(i_)} atoms)")

    # ---- alpha864_l12: bcc-I dual-12, n_a=n_b=6 n_c=3, 432 I / 432 Ag
    ag, i_, box, diag = build_alpha(A_ALPHA, 6, 6, 3, a.seed, a.min_dist)
    _check_counts("alpha864_l12", ag, i_, 432, 432)
    dmin = _check_min_dist("alpha864_l12", ag, i_, box[0], box[1], box[2], 0.0, 0.0, 0.0, a.min_dist)
    comment = (
        f"# AgI alpha864_l12 (alpha Im-3m, dual-12 {{110}}) -- built by "
        f"build_agi_stage2_cells.py; a={A_ALPHA} A (experimental starting guess); "
        f"seed={a.seed}; <110>/<110>/[001] orthorhombic setting, n_a=6 n_b=6 n_c=3 "
        f"(box-a 12, box-b 12 {{110}} planes -- BOTH in-plane axes -- box-c [001] "
        f"6 {{200}} planes); {len(ag)} Ag on random tetrahedral I-frame interstitials "
        f"(min-sep {a.min_dist} A, reject-and-redraw, rejected {diag['n_rej_i']} on Ag-I / "
        f"{diag['n_rej_ag']} on Ag-Ag); types 1=Ag 2=I; min interatomic distance {dmin:.4f} A")
    p_alpha864 = out_dir / "agi_st2_alpha864_l12_built.data"
    write_lammps_data(p_alpha864, box[0], box[1], box[2], 0.0, 0.0, 0.0, ag, i_, comment)
    print(f"  wrote {p_alpha864}  ({len(ag) + len(i_)} atoms)")

    print("\n=== alpha864_l12 dual-12 plane-count self-test (audit tool parent mode) ===")
    _check_alpha864_planes(str(p_alpha864))

    print("\nall four cells built and self-tested OK")
    return dict(alpha512=str(p_alpha512), hcp432=str(p_hcp432),
                cubic512=str(p_cubic512), alpha864_l12=str(p_alpha864))


if __name__ == "__main__":
    main()
