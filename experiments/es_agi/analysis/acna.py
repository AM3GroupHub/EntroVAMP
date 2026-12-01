"""Adaptive common-neighbour analysis (a-CNA) of one sublattice, and the Ag-Ag g(r) peak.

A cell is the dump's ``(lx, ly, lz, xy, xz, yz)`` tuple or the (3, 3) matrix of row lattice
vectors ``entrovamp.es.lammps_frames.read_frame_at`` returns; :func:`cell_tuple` reads the
same doubles back. No model: an independent check on the learned CVs.
"""
from __future__ import annotations

import math

import numpy as np

# a-CNA local-cutoff prefactors (Stukowski, MSMSE 20, 045021 (2012)).
#   FCC/HCP: the 12 first neighbours sit at r1; the cutoff must land midway to the
#   second shell.  For fcc, mean(r_1..r_12) = a/sqrt(2) and the midpoint between shell 1
#   (a/sqrt(2)) and shell 2 (a) is a(1+sqrt(2))/(2 sqrt(2)) -> prefactor (1+sqrt(2))/2.
_F_FCC = (1.0 + math.sqrt(2.0)) / 2.0                       # 1.2071
#   BCC: shells are 8 at sqrt(3)a/2, 6 at a, 12 at sqrt(2)a, so the cutoff must land
#   midway between shell 2 and shell 3, at a(1+sqrt(2))/2.  mean(r_1..r_14) =
#   (8*sqrt(3)/2 + 6)/14 * a = (2 sqrt(3) + 3)/7 * a, hence the prefactor below.
_F_BCC = ((1.0 + math.sqrt(2.0)) / 2.0) * (7.0 / (2.0 * math.sqrt(3.0) + 3.0))  # 1.3072
_NQ = 20      # nearest neighbours queried per atom; must exceed 14 with headroom, so
              # that an over-coordinated (i.e. non-crystalline) atom is detected as such
              # rather than silently truncated to exactly 14 and mislabelled bcc.

# The four reference signature multisets.  bcc is 8 x (6,6,6) from the 8 first-shell
# neighbours plus 6 x (4,4,4) from the 6 second-shell ones -- a bcc atom's CNA
# neighbourhood is 14 atoms, not 12, which is why it needs its own local cutoff above.
_CNA_SIGS = {
    "fcc": {(4, 2, 1): 12},
    "hcp": {(4, 2, 1): 6, (4, 2, 2): 6},
    "bcc": {(6, 6, 6): 8, (4, 4, 4): 6},
    "ico": {(5, 5, 5): 12},
}
LABELS = ("fcc", "hcp", "bcc", "ico", "other")


def _longest_chain(adj):
    """CNA's third index: bonds in the longest continuous chain (a longest TRAIL).

    A trail may revisit a NODE but never reuses a BOND.  That distinction is the whole
    ballgame for bcc: bcc's signatures are (4,4,4) and (6,6,6), whose bond graphs are a
    4-ring and a 6-ring, and a longest *simple path* returns 3 and 5 for those -- so
    every bcc atom would be classified "other".  A longest trail closes the ring and
    returns 4 and 6.  It is also still 1 for two disjoint bonds (fcc's (4,2,1)) and 2
    for two bonds sharing a node (hcp's (4,2,2)).

    Brute-force DFS over unused edges is correct and fast enough: the graph spans the
    common neighbours of ONE bonded pair, so it never exceeds ~6 nodes and ~6 bonds.
    """
    n = adj.shape[0]
    if n == 0:
        return 0
    edges = [(int(i), int(j)) for i in range(n) for j in range(i + 1, n) if adj[i, j]]
    if not edges:
        return 0
    inc = [[] for _ in range(n)]
    for e, (i, j) in enumerate(edges):
        inc[i].append((e, j))
        inc[j].append((e, i))
    best = 0

    def dfs(node, used, depth):
        nonlocal best
        if depth > best:
            best = depth
        for e, nxt in inc[node]:
            bit = 1 << e
            if not (used & bit):
                dfs(nxt, used | bit, depth + 1)

    for i in range(n):
        dfs(i, 0, 0)
    return best


def acna(box, points):
    """Adaptive CNA -> array of labels in {fcc, hcp, bcc, ico, other}, one per point.

    ``box`` is a ``freud.box.Box``; ``points`` are already wrapped into it.
    """
    import freud

    n = len(points)
    labels = np.full(n, "other", dtype=object)
    if n < _NQ + 1:
        return labels

    nq = min(_NQ, n - 1)
    nl = (
        freud.locality.AABBQuery(box, points)
        .query(points, {"num_neighbors": nq, "exclude_ii": True})
        .toNeighborList()
    )
    # Dense distance table restricted to the nq nearest of each atom.  Everything a-CNA
    # asks -- "is l within r_cut of k?" -- lives inside that set for any structure whose
    # coordination is <= nq, and an atom that needs more than nq is by construction not
    # one of the four motifs, so `inf` is the right answer for it.
    D = np.full((n, n), np.inf)
    D[nl.query_point_indices, nl.point_indices] = nl.distances

    dsort = np.sort(D, axis=1)
    r_fcc = _F_FCC * dsort[:, :12].mean(axis=1)
    r_bcc = _F_BCC * dsort[:, :14].mean(axis=1)

    for i in range(n):
        for rc, ncoord, cands in (
            (r_fcc[i], 12, ("fcc", "hcp", "ico")),
            (r_bcc[i], 14, ("bcc",)),
        ):
            A = D < rc
            nbr_i = np.flatnonzero(A[i])
            if nbr_i.size != ncoord:
                continue
            counts = {}
            for j in nbr_i:
                common = np.flatnonzero(A[i] & A[j])
                sub = A[np.ix_(common, common)]
                sub = sub & sub.T
                # Dense-subgraph early exit.  Every reference signature has
                # n_common <= 6 and n_bonds <= 6, and a trail is bounded by the bond
                # count -- so a denser subgraph can never match any motif, and the
                # exhaustive trail DFS on it (exponential in bonds, minutes per frame on
                # disordered frames) is pure waste.  The placeholder trail value -1
                # keeps the signature well-formed while guaranteeing the multiset
                # comparison fails -- the verdict the full computation would reach.
                n_bonds = int(sub.sum() // 2)
                if common.size > 6 or n_bonds > 6:
                    sig = (int(common.size), n_bonds, -1)
                else:
                    sig = (int(common.size), n_bonds, _longest_chain(sub))
                counts[sig] = counts.get(sig, 0) + 1
            for name in cands:
                if counts == _CNA_SIGS[name]:
                    labels[i] = name
                    break
            if labels[i] != "other":
                break
    return labels


# ----------------------------------------------------------------------- geometry
def cell_tuple(cell) -> tuple:
    """(3, 3) row-vector cell -> the dump's ``(lx, ly, lz, xy, xz, yz, origin)``.

    The origin is (0, 0, 0), the census's ``with_origin``: wrapping goes through
    ``frac -= floor(frac)``, so the origin only picks which periodic image each atom
    lands in -- a rigid shift that changes no distance and no a-CNA label.
    """
    c = np.asarray(cell, dtype=np.float64)
    if c[0, 1] != 0.0 or c[0, 2] != 0.0 or c[1, 2] != 0.0:
        raise ValueError(f"not a LAMMPS restricted-triclinic cell: {c.tolist()}")
    return (c[0, 0], c[1, 1], c[2, 2], c[1, 0], c[2, 0], c[2, 1], (0.0, 0.0, 0.0))


def h_matrix(cell):
    lx, ly, lz, xy, xz, yz = cell[:6]
    return np.array([[lx, xy, xz], [0.0, ly, yz], [0.0, 0.0, lz]])


def to_freud_box(cell):
    import freud

    lx, ly, lz, xy, xz, yz = cell[:6]
    # freud's tilt factors are DIMENSIONLESS fractions of the trailing edge, LAMMPS'
    # are lengths.  Passing LAMMPS' numbers straight in silently shears the box by a
    # factor of ~L, which would wreck every neighbour list built from it.
    return freud.box.Box(Lx=lx, Ly=ly, Lz=lz, xy=xy / ly, xz=xz / lz, yz=yz / lz)


def wrap_into_box(coords, cell):
    """Unwrapped Cartesian -> freud-convention (origin-centred) wrapped Cartesian."""
    h = h_matrix(cell)
    frac = np.linalg.solve(h, (coords - np.asarray(cell[6])).T).T
    frac -= np.floor(frac)
    return (h @ (frac - 0.5).T).T


def acna_fractions(cell, positions) -> dict:
    """Fraction of ``positions`` labelled fcc / hcp / bcc / ico / other by a-CNA.

    ``cell`` (3, 3) row vectors, ``positions`` (n, 3) in Angstrom (unwrapped is fine).
    The census's ``i_framework``, a-CNA half: keys without its ``acna_`` prefix.
    """
    ct = cell_tuple(cell)
    labels = acna(to_freud_box(ct), wrap_into_box(np.asarray(positions, np.float64), ct))
    n = len(labels)
    return {k: float((labels == k).sum()) / n for k in LABELS}


def min_image_dists(cell, A, B, self_pairs=False):
    """All minimum-image distances between rows of A and rows of B (fractional round)."""
    h = np.asarray(cell, dtype=np.float64)
    hinv = np.linalg.inv(h)
    df = (A @ hinv)[:, None, :] - (B @ hinv)[None, :, :]
    df -= np.round(df)
    d = np.linalg.norm(df @ h, axis=-1)
    if self_pairs:
        np.fill_diagonal(d, np.inf)
    return d


def peak(cell, A, rmax=8.0, dr=0.05):
    """Position (A) of the first g(r) peak of the sublattice A, between 2 and 6 A.

    The QC gate's reading of Ag order: a histogram at dr = 0.05 A normalised by the
    ideal-gas count, smoothed by a 3-bin running mean, arg-max in [2, 6] A. The
    disordered (superionic) Ag peak sits near 3.0 A, the ordered one near 4.6 A; the
    census calls the Ag sublattice ORDERED above 3.5 A.
    """
    d = min_image_dists(cell, A, A, self_pairs=True)
    dv = d[np.triu_indices(d.shape[0], k=1)]
    V = float(abs(np.linalg.det(np.asarray(cell, dtype=np.float64))))
    bins = np.arange(0.0, rmax + dr, dr)
    r = 0.5 * (bins[:-1] + bins[1:])
    h, _ = np.histogram(dv, bins=bins)
    ideal = (A.shape[0] * (A.shape[0] - 1) / 2.0) * 4 * np.pi * r ** 2 * dr / V
    g = np.convolve(np.where(ideal > 0, h / ideal, 0.0), np.ones(3) / 3, mode="same")
    m = (r >= 2.0) & (r <= 6.0)
    return float(r[m][np.argmax(g[m])])
