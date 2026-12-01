"""The snapshot cameras of the paper's AgI figures (Fig. 4, Extended Data Figs. 1 and 2).

The diagnosis page of ``experiments/es_agi/analysis/`` draws the iodine snapshots of a run
with these functions: ``product_panel``, ``intermediate_panel`` and ``alpha_panel`` place the
camera along a close-packed zone axis and letter the stacking; ``Frame`` holds one snapshot.
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

# snapshot geometry: the render scripts' constants, unchanged
RADIUS = 1.3
EDGE_W = 0.14
DPI = 600
SIZE_IN = (1.036, 0.935)
SIZE_PX = (round(SIZE_IN[0] * DPI), round(SIZE_IN[1] * DPI))     # (622, 561)
DEDUP_A = 1.5
COLUMN_TOL_A = 1.5
EXTRA_A = 5.0
A_PER_PX = 0.056
WINDOW_FRAC = 0.95
N_LAYERS = 8
LAYER_GAP_A = 1.4
LETTER_MIN_R = 0.8
LETTER_MIN_CP = 0.7
CLASSES = ("Na", "Mg", "Al", "Si")          # the extxyz stand-ins for bcc, hcp, fcc, other


@dataclass
class Frame:
    """One iodine snapshot: positions (n, 3) A, cell rows a, b, c, class stand-in per atom, ids."""
    positions: np.ndarray
    cell: np.ndarray
    names: np.ndarray
    ids: np.ndarray


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def cell_info(frame: Frame):
    M = np.asarray(frame.cell, float).T              # columns a, b, c
    o = np.zeros(3)
    corners = np.array([o + M @ np.array(f) for f in itertools.product((0, 1), repeat=3)])
    return M, o, corners


def neighbour_vectors(frame: Frame, cutoff: float):
    """Every ordered pair (i, j) with periodic vector 0 < |r_j - r_i| <= cutoff, as OVITO's
    ``CutoffNeighborFinder`` gives them. Returns (pairs (m, 2), vectors (m, 3)), sorted by i."""
    H = np.asarray(frame.cell, float)
    pos = np.asarray(frame.positions, float)
    hin = np.linalg.inv(H)
    df = (pos[None, :, :] - pos[:, None, :]) @ hin        # [i, j] = r_j - r_i, fractional
    df -= np.round(df)
    vol = abs(np.linalg.det(H))
    # perpendicular cell widths; with minimum-image differences, images up to
    # ceil(cutoff / width) along each axis hold every neighbour within the cutoff
    reach = [math.ceil(cutoff / (vol / np.linalg.norm(np.cross(H[(k + 1) % 3], H[(k + 2) % 3]))))
             for k in range(3)]
    I, J, V = [], [], []
    for img in itertools.product(*(range(-m, m + 1) for m in reach)):
        d = (df + np.array(img, float)) @ H
        r2 = (d * d).sum(-1)
        i, j = np.nonzero((r2 <= cutoff * cutoff) & (r2 > 1e-12))
        I.append(i)
        J.append(j)
        V.append(d[i, j])
    I, J, V = np.concatenate(I), np.concatenate(J), np.concatenate(V)
    order = np.argsort(I, kind="stable")
    return np.stack([I[order], J[order]], 1), V[order]


def nearest_vectors(frame: Frame, n_nb: int) -> np.ndarray:
    """For each atom, its n_nb nearest periodic neighbour vectors in increasing distance. (n, n_nb, 3)."""
    n = len(frame.positions)
    H = np.asarray(frame.cell, float)
    cutoff = 1.5 * (abs(np.linalg.det(H)) / n) ** (1.0 / 3.0)
    while True:
        pairs, vec = neighbour_vectors(frame, cutoff)
        counts = np.bincount(pairs[:, 0], minlength=n)
        if counts.min() >= n_nb:
            break
        cutoff *= 1.3
    out = np.empty((n, n_nb, 3))
    start = np.r_[0, np.cumsum(counts)]
    for i in range(n):
        v = vec[start[i]:start[i + 1]]
        out[i] = v[np.argsort((v * v).sum(-1), kind="stable")[:n_nb]]
    return out


def nn_directions(frame: Frame, n_nb=12, cos_tol=0.95, min_frac=0.03):
    """Clustered folded nearest-neighbour bond directions: [(bond count, unit direction)], densest first."""
    u = nearest_vectors(frame, n_nb).reshape(-1, 3)
    u = u / np.linalg.norm(u, axis=1)[:, None]
    ref = unit([1.0, 0.31, 0.17])
    u = np.where((u @ ref)[:, None] < 0, -u, u)
    out, rem = [], u
    while len(rem) > min_frac * len(u):
        cnt = (np.abs(rem @ rem.T) > cos_tol).sum(1)
        c = rem[cnt.argmax()]
        m = np.abs(rem @ c) > cos_tol
        mean = unit((rem[m] * np.sign(rem[m] @ c)[:, None]).mean(0))
        out.append((int(m.sum()), mean))
        rem = rem[~m]
    return out


def proj_cell_area(M, d):
    a, b, c = M.T
    return sum(abs(d @ np.cross(x, y)) for x, y in ((a, b), (b, c), (c, a)))


def close_packed_camera(frame: Frame) -> dict:
    """Close-packed plane normal n (screen up) and in-plane close-packed direction u (view) of a frame."""
    M, _, _ = cell_info(frame)
    dirs = nn_directions(frame)
    D = np.array([d for _, d in dirs])
    W = np.array([w for w, _ in dirs])
    chat = unit(M[:, 2])
    cands = []
    for i, j, k in itertools.combinations(range(len(D)), 3):
        ang = np.degrees(np.arccos(np.clip(np.abs([D[i] @ D[j], D[j] @ D[k], D[i] @ D[k]]), 0, 1)))
        if np.all(np.abs(ang - 60) < 8):
            n = unit(np.cross(D[i], D[j]))
            if abs(n @ D[k]) < 0.1:
                cands.append((W[[i, j, k]].sum(), n, (i, j, k)))
    best_w = max(c[0] for c in cands)
    planes = [c for c in cands if c[0] >= 0.97 * best_w]
    options = []
    for w, n, trip in planes:
        for t in trip:
            options.append((proj_cell_area(M, D[t]), -abs(n @ chat), n, D[t], len(planes)))
    amin = min(o[0] for o in options)
    options.sort(key=lambda o: (round(o[0] / amin * 50), o[1]))
    area, _, n, u, n_planes = options[0]
    s = np.array([1.0, 1.0, 1.0]) @ M.T
    n = n if n @ s >= 0 else -n
    u = u if u @ s >= 0 else -u
    return dict(normal=n, axis=u, n_equiv_planes=n_planes,
                clusters=[(w, d.round(4).tolist()) for w, d in dirs])


def camera_v2(frame: Frame) -> dict:
    geo = close_packed_camera(frame)
    n, u = geo["normal"], geo["axis"]
    _, _, corners = cell_info(frame)
    return dict(dir=u, up=unit(n - (n @ u) * u), center=corners.mean(0), geo=geo)


def column_repeat(frame: Frame, d):
    """Median repeat distance along d between atoms on the same projected column."""
    idx, vec = neighbour_vectors(frame, 12.0)
    par = vec @ d
    perp = np.linalg.norm(vec - par[:, None] * d, axis=1)
    m = (perp < COLUMN_TOL_A) & (np.abs(par) > 1.0)
    first = {}
    for i, p in zip(idx[m, 0], np.abs(par[m])):
        first[i] = min(first.get(i, np.inf), p)
    return float(np.median(list(first.values()))), len(first) / len(frame.positions)


def inside(poly, xy):
    ok = np.ones(len(xy), bool)
    for p, q in zip(poly, np.roll(poly, -1, axis=0)):
        e = q - p
        ok &= (e[0] * (xy[:, 1] - p[1]) - e[1] * (xy[:, 0] - p[0])) >= 0
    return ok


def slab_atoms(frame: Frame, cam, period, poly, offset=0.0, return_index=False):
    """One column repeat thick along the view, through the cell centre, one atom per projected
    column, inside the screen polygon ``poly``."""
    M, _, corners = cell_info(frame)
    center = corners.mean(0) + offset * cam["dir"]
    d, up = cam["dir"], cam["up"]
    right = np.cross(d, up)
    pos = np.asarray(frame.positions, float)
    img = np.array(list(itertools.product(range(-2, 3), repeat=3)))
    shifts = img @ M.T
    P = (pos[None, :, :] + shifts[:, None, :]).reshape(-1, 3)
    T = np.tile(np.asarray(frame.names), len(shifts))
    depth0 = (pos - center) @ d
    nb = 72
    hist = np.bincount(((depth0 % period) / period * nb).astype(int) % nb, minlength=nb)
    smooth = hist + np.roll(hist, 1) + np.roll(hist, -1)
    gap = (np.argmin(smooth) + 0.5) / nb * period
    lo = gap + np.round((-period / 2 - gap) / period) * period
    dP = (P - center) @ d
    relP = P - cam["center"]
    in_hull = inside(poly, np.c_[relP @ right, relP @ up])
    xy = np.c_[relP @ right, relP @ up]

    def pick(keep):
        idx = np.where(keep & in_hull)[0]
        chosen = []
        for i in idx[np.argsort(np.abs(dP[idx]))]:
            if all(np.linalg.norm(xy[i] - xy[j]) > DEDUP_A for j in chosen):
                chosen.append(i)
        return np.sort(chosen)

    by_layer = pick((dP >= lo) & (dP < lo + period))
    by_column = pick(np.abs(dP) < period)
    layered = len(by_layer) >= len(by_column)
    chosen = by_layer if layered else by_column
    out = (P[chosen], T[chosen], layered)
    if return_index:
        n = len(pos)
        out += (chosen % n, img[chosen // n])
    return out


def stacking_letters(pos, names, cam, row_period, y_min=-np.inf, y_max=np.inf):
    """[(y, letter or None, 'h'/'c'/None)] bottom to top; letters named in order of first appearance."""
    cp = np.isin(names, ["Mg", "Al"])
    right = np.cross(cam["dir"], cam["up"])
    rel = pos - cam["center"]
    x, y = rel @ right, rel @ cam["up"]
    order = np.argsort(y)
    layers, cur = [], [order[0]]
    for i, j in zip(order[:-1], order[1:]):
        if y[j] - y[i] > LAYER_GAP_A:
            layers.append(cur)
            cur = []
        cur.append(j)
    layers.append(cur)
    ks, prev = [], None
    for L in layers:
        L = np.array(L)
        Lc = L[cp[L]]
        m = np.exp(2j * np.pi * x[Lc] / row_period).mean() if len(Lc) else 0
        if len(Lc) < 3 or len(Lc) < LETTER_MIN_CP * len(L) or abs(m) < LETTER_MIN_R:
            ks.append((y[L].mean(), None))
            continue
        ph = np.angle(m) / (2 * np.pi)
        if prev is None:
            k = 0
        else:
            dph = (ph - prev[0] + 0.5) % 1.0 - 0.5
            k = (prev[1] + int(round(3 * dph))) % 3
        prev = (ph, k)
        ks.append((y[L].mean(), k))
    out, names_map = [], {}
    for i, (yy, k) in enumerate(ks):
        if not (y_min <= yy <= y_max):
            continue
        hc = None
        if 0 < i < len(ks) - 1 and None not in (k, ks[i - 1][1], ks[i + 1][1]):
            hc = "h" if ks[i - 1][1] == ks[i + 1][1] else "c"
        if k is not None and k not in names_map:
            names_map[k] = "ABC"[len(names_map)]
        out.append((yy, names_map.get(k), hc))
    return out


def layers_per_period(frame: Frame, normal) -> int:
    """Connected components of the in-layer neighbour graph (bonds nearly perpendicular to ``normal``)."""
    idx, vec = neighbour_vectors(frame, 5.3)
    par = np.arange(len(frame.positions))

    def root(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i, j in idx[np.abs(vec @ normal) < 0.8]:
        par[root(i)] = root(j)
    return len({root(i) for i in range(len(frame.positions))})


def bcc110_up(frame: Frame, cam) -> np.ndarray:
    """Screen up: the bcc {110} normal closest to cam['up'] and perpendicular to the view."""
    dirs = [d for _, d in nn_directions(frame, n_nb=8)][:4]
    normals = [unit(np.cross(x, y)) for x, y in itertools.combinations(dirs, 2)]
    normals = [m for m in normals if abs(m @ cam["dir"]) < 0.1]
    m = max(normals, key=lambda m: abs(m @ cam["up"]))
    m = m if m @ cam["up"] > 0 else -m
    return unit(m - (m @ cam["dir"]) * cam["dir"])


def phase_field(frame: Frame, product):
    """The dominant parent/product modulation of a frame: (G, its amplitude)."""
    typ = np.asarray(frame.names)
    s_ = np.where(typ == "Na", -1.0, np.where(np.isin(typ, product), 1.0, 0.0))
    M = np.asarray(frame.cell, float).T
    pos = np.asarray(frame.positions, float)
    cands = []
    for hkl in itertools.product(range(-3, 4), repeat=3):
        if hkl <= (0, 0, 0):
            continue
        G = 2 * np.pi * np.linalg.inv(M).T @ np.array(hkl)
        cands.append((abs((s_ * np.exp(1j * pos @ G)).sum()) / len(s_), G))
    smax = max(c[0] for c in cands)
    S, G = min((c for c in cands if c[0] >= 0.9 * smax), key=lambda c: np.linalg.norm(c[1]))
    return G, float(S)


def choose_axis(prod: Frame, inter: Frame, cam, product):
    """Of the product's in-plane close-packed directions, the one most nearly in the
    intermediate's interface plane, and its angle to that plane (deg)."""
    G, _ = phase_field(inter, product)
    g = unit(G)
    n = cam["up"]
    cands = [unit(np.array(d)) for _, d in cam["geo"]["clusters"]]
    cands = [u for u in cands if abs(u @ n) < 0.1][:3]
    u = min(cands, key=lambda u: abs(u @ g))
    M = np.asarray(prod.cell, float).T
    u = u if u @ M.sum(1) >= 0 else -u
    return u, float(np.degrees(np.arcsin(abs(u @ g))))


def _layers(y):
    order = np.argsort(y)
    layers, cur = [], [order[0]]
    for i, j in zip(order[:-1], order[1:]):
        if y[j] - y[i] > LAYER_GAP_A:
            layers.append(cur)
            cur = []
        cur.append(j)
    layers.append(cur)
    return layers


def own_layers(frame: Frame, cam, rect_ext, n_layers=None):
    """The frame's own central N_LAYERS layers."""
    n_layers = n_layers or N_LAYERS
    per, _ = column_repeat(frame, cam["dir"])
    pos, names, _ = slab_atoms(frame, cam, per, rect_ext)
    y = (pos - cam["center"]) @ cam["up"]
    layers = _layers(y)
    ly = np.array([y[L].mean() for L in layers])
    k0 = min(range(len(layers) - n_layers + 1), key=lambda k: abs(ly[k:k + n_layers].mean()))
    keep = np.concatenate(layers[k0:k0 + n_layers])
    return pos[keep], names[keep]


def frac_coords(frame: Frame):
    M = np.asarray(frame.cell, float).T
    o = np.zeros(3)
    return M, o, np.linalg.solve(M, (np.asarray(frame.positions, float) - o).T).T


def track(prod: Frame, frame: Frame, idx_p, img_p):
    """Product atoms idx_p (images img_p) found in ``frame`` by id."""
    _, _, sp = frac_coords(prod)
    Mf, of, sf = frac_coords(frame)
    row = {int(i): k for k, i in enumerate(np.asarray(frame.ids))}
    k = np.array([row[int(i)] for i in np.asarray(prod.ids)[idx_p]])
    s = sf[k] + np.round(sp[idx_p] - sf[k]) + img_p
    return s @ Mf.T + of, np.asarray(frame.names)[k]


def _windows():
    """The panel's screen rectangles (A, about the camera centre)."""
    W, H = SIZE_PX
    win_w, win_h = W * A_PER_PX * WINDOW_FRAC, H * A_PER_PX * WINDOW_FRAC
    inset = RADIUS + EDGE_W
    rect = np.array([[-win_w / 2 + inset, -win_h / 2 + inset], [win_w / 2 - inset, -win_h / 2 + inset],
                     [win_w / 2 - inset, win_h / 2 - inset], [-win_w / 2 + inset, win_h / 2 - inset]])
    rect_ext = rect + np.array([0, 1]) * np.sign(rect[:, 1:2]) * (EXTRA_A + 4.0)
    fw, fh = W * A_PER_PX, H * A_PER_PX
    full_rect = np.array([[-fw / 2 + inset, -fh / 2 + inset], [fw / 2 - inset, -fh / 2 + inset],
                          [fw / 2 - inset, fh / 2 - inset], [-fw / 2 + inset, fh / 2 - inset]])
    return rect, rect_ext, full_rect


def _screen(pos, names, cam):
    """The shown atoms centred in the panel and projected, far first. Returns xy (n, 2) A, names, the
    centring shift along up."""
    right = np.cross(cam["dir"], cam["up"])
    rel = pos - cam["center"]
    xc = (np.max(rel @ right) + np.min(rel @ right)) / 2
    yc = (np.max(rel @ cam["up"]) + np.min(rel @ cam["up"])) / 2
    center = cam["center"] + xc * right + yc * cam["up"]
    rel = pos - center
    x, y, depth = rel @ right, rel @ cam["up"], rel @ cam["dir"]
    order = np.argsort(-depth)
    return np.c_[x, y][order], np.asarray(names)[order], yc


def canon(hc, pmax=None):
    """Shortest repeating unit of an h/c string in its lowest rotation, or None unless shown twice."""
    if not hc or "?" in hc:
        return None
    for p in range(1, (pmax or len(hc)) + 1):
        if 2 * p > len(hc):
            return None
        if all(hc[i] == hc[i % p] for i in range(len(hc))):
            rots = [hc[i:p] + hc[:i] for i in range(p)]
            return min(rots)
    return None


def product_panel(prod: Frame, inter: Frame, product_classes, flip: bool = False) -> dict:
    """The product snapshot of one row: camera along the close-packed zone axis nearest the
    intermediate's interface plane, the central N_LAYERS layers, the stacking letters. ``flip`` turns the
    camera 180 deg about the view first. Returns xy, names, letters, layer_y, hc, unit (top down) and cam."""
    _, rect_ext, _ = _windows()
    cam = camera_v2(prod)
    if flip:
        cam = dict(cam, up=-cam["up"], geo=dict(cam["geo"], normal=-cam["geo"]["normal"]))
    u, _off = choose_axis(prod, inter, cam, list(product_classes))
    cam = dict(cam, dir=u, up=unit(cam["up"] - (cam["up"] @ u) * u))
    _, _, corners = cell_info(prod)
    pcam = dict(cam, center=corners.mean(0))
    period, _ = column_repeat(prod, cam["dir"])
    pos_e, names_e, _, idx_e, img_e = slab_atoms(prod, pcam, period, rect_ext, return_index=True)
    y = (pos_e - pcam["center"]) @ cam["up"]
    layers = _layers(y)
    ly = np.array([y[L].mean() for L in layers])
    start = min(range(len(layers) - N_LAYERS + 1), key=lambda k: abs(ly[k:k + N_LAYERS].mean()))
    keep = np.concatenate(layers[start:start + N_LAYERS])
    idx, img = idx_e[keep], img_e[keep]
    rowp = float(np.linalg.norm(nearest_vectors(prod, 12).reshape(-1, 3), axis=1).mean()) \
        * np.sqrt(3) / 2
    letters = stacking_letters(pos_e, names_e, pcam, rowp,
                               y_min=ly[start] - 0.5, y_max=ly[start + N_LAYERS - 1] + 0.5)
    lpp = layers_per_period(prod, cam["up"])
    pos, names = track(prod, prod, idx, img)
    xy, names, yc = _screen(pos, names, pcam)
    top_down = letters[::-1]
    hc = "".join(h or "?" for _, _, h in top_down)
    unit_ = canon(hc[:lpp] * 2, lpp) if len(hc) >= lpp else None
    return dict(xy=xy, names=names, cam=cam, frame=prod,
                letters="".join(L or "?" for _, L, _ in top_down),
                layer_y=np.array([yy - yc for yy, _, _ in top_down], float),
                hc=hc, layers_per_period=lpp, unit=unit_ or "",
                view=np.stack([cam["dir"], cam["up"]]))


def intermediate_panel(prod: dict, inter: Frame) -> dict:
    """The row's transition snapshot: the product's view and layer normal carried into this frame
    by the cell map (u -> F u, n -> F^-T n), its own central layers."""
    _, rect_ext, _ = _windows()
    _, _, corners = cell_info(inter)
    src_cam, src = prod["cam"], prod["frame"]
    Fm = np.asarray(inter.cell, float).T @ np.linalg.inv(np.asarray(src.cell, float).T)
    u_i = unit(Fm @ src_cam["dir"])
    n_i = unit(np.linalg.inv(Fm).T @ src_cam["up"])
    fcam = dict(src_cam, center=corners.mean(0), dir=u_i, up=unit(n_i - (n_i @ u_i) * u_i))
    pos, names = own_layers(inter, fcam, rect_ext)
    xy, names, _ = _screen(pos, names, fcam)
    return dict(xy=xy, names=names, letters="", layer_y=np.zeros(0), hc="", unit="",
                view=np.stack([fcam["dir"], fcam["up"]]))


def alpha_panel(frame: Frame) -> dict:
    """The start row's snapshot: down bcc [001], screen up the bcc {110} normal, one slab over the
    full panel."""
    _, _, full_rect = _windows()
    M, _, corners = cell_info(frame)
    cz, cx = unit(M[:, 2]), unit(M[:, 0])
    d111 = [d for _, d in nn_directions(frame, n_nb=8)][:4]
    cand = [unit(x + s * y) for i, x in enumerate(d111) for y in d111[i + 1:] for s in (1, -1)]
    z = max(cand, key=lambda v: abs(v @ cz))
    z = z if z @ cz > 0 else -z
    up = bcc110_up(frame, dict(dir=z, up=cx))
    cam = dict(dir=z, up=up, center=corners.mean(0))
    period, _ = column_repeat(frame, z)
    pos, names, _ = slab_atoms(frame, cam, period, full_rect)
    xy, names, _ = _screen(pos, names, cam)
    return dict(xy=xy, names=names, letters="", layer_y=np.zeros(0), hc="", unit="",
                view=np.stack([z, up]))


def class_codes(names) -> np.ndarray:
    return np.array([CLASSES.index(n) for n in names], np.int8)
