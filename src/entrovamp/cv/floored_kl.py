r"""The endpoint-anchored floored-KL class CV (:class:`FlooredKLCV`) and the measurements that build it.

    p_i        = softmax(logits_i)
    q^eps      = q_ref with the states outside the reference block floored at eps (baked in)
    s_i        = D_KL(p_i || q^eps) = sum_k p_k (log p_k - log q^eps_k)
    CV         = mean over the headed atoms of s_i     (nats, at most -log eps)

The reference basin is CV ~ 0 and every other basin is high, so the direction of "ordering" depends on
the reference. ``q_ref`` is the pooled mean softmax over the reference phase's held-out test frames.
Logits come from a GNN checkpoint (:func:`measure_q_ref`) or a feature head on stored features
(:func:`measure_q_ref_features`); an exported CV runs on the checkpoint's registered supercell only.
"""
# No `from __future__ import annotations`: TorchScript cannot resolve stringified class attribute annotations.
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from .wrappers import EncoderLogits, load_encoder_logits


# Do not simplify build_log_q_eps and floored_kl: the measured CV and the biased CV must be one arithmetic.

def build_log_q_eps(q_ref: torch.Tensor, ref_states: torch.Tensor,
                    eps: float) -> torch.Tensor:
    """``log q^eps`` (K,) from ``q_ref`` (K,) float64: complement states at ``eps``, the reference block
    rescaled so the vector sums to 1. Requires ``0 < eps < 1 / n_complement`` (else -inf / NaN)."""
    K = q_ref.numel()
    comp = torch.ones(K, dtype=torch.bool)
    comp[ref_states] = False
    n_comp = int(comp.sum())
    eps = float(eps)
    if not eps > 0.0:
        raise ValueError(f"eps must be > 0, got {eps!r}")
    if n_comp > 0 and eps >= 1.0 / n_comp:
        raise ValueError(
            f"eps = {eps!r} is outside the domain of the floored reference: "
            f"with {n_comp} complement states the reference block is rescaled "
            f"by (1 - n_comp * eps) = {1.0 - n_comp * eps:.6g} <= 0, so "
            f"log q^eps would be -inf/NaN. Require eps < 1/n_comp = "
            f"{1.0 / n_comp:.6g}."
        )
    ref_mass = float(q_ref[ref_states].sum())
    if not ref_mass > 0.0:
        raise ValueError(
            f"q_ref carries no mass on the reference states (sum = {ref_mass!r}); "
            f"the reference block cannot be renormalised"
        )
    q = torch.empty(K, dtype=torch.float64)
    q[comp] = eps
    q[ref_states] = (q_ref[ref_states] / q_ref[ref_states].sum()
                     * (1.0 - int(comp.sum()) * eps))
    return q.log()


def floored_kl(logits: torch.Tensor, log_q_eps: torch.Tensor) -> torch.Tensor:
    """Per-atom s_i = sum_k p_k (log p_k - log q^eps_k), through log_softmax: 0 log 0 -> 0, no NaN."""
    logp = torch.nn.functional.log_softmax(logits, dim=-1)
    return (logp.exp() * (logp - log_q_eps)).sum(-1)


def class_mass(logits: torch.Tensor, block_states: torch.Tensor) -> torch.Tensor:
    """Per-atom P_class = sum over ``block_states`` of softmax(logits): a monitor or wall argument, not a
    METAD ARG (its gradient dies as the block saturates)."""
    p = torch.softmax(logits, dim=-1)
    return p.index_select(-1, block_states).sum(-1)


class FlooredKLCV(nn.Module):
    """Mean over the headed atoms of D_KL(p_i || q^eps), nats: ``forward(positions (N,3) f64, cell (3,3)
    f64) -> 0-d f64``. ``log_q_eps`` is a buffer, baked into the export; the metatomic exporter reads the
    graph cutoff off ``encoder_logits``."""

    n_states: int
    n_complement_states: int
    eps: float
    ceiling: float
    ref_states: List[int]
    symbol: str

    def __init__(self, encoder_logits: EncoderLogits, log_q_eps: torch.Tensor,
                 eps: float, ref_states: Sequence[int], symbol: str):
        super().__init__()
        self.encoder_logits = encoder_logits
        self.register_buffer("log_q_eps", log_q_eps.detach().to(torch.float64))
        self.n_states = int(log_q_eps.numel())
        self.ref_states = [int(k) for k in ref_states]
        self.n_complement_states = self.n_states - len(self.ref_states)
        self.eps = float(eps)
        self.ceiling = -math.log(float(eps))    # hard upper bound (minus H(p))
        self.symbol = str(symbol)

    def logits(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        """Per-atom pre-softmax logits (N_e, K) -- the raw read-out."""
        return self.encoder_logits(positions, cell)

    def probabilities(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        """Per-atom soft state assignment p (N_e, K), rows summing to 1."""
        return torch.softmax(self.encoder_logits(positions, cell), dim=-1)

    def per_atom(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        """Per-atom floored KL s_i (N_e,) of the headed element, >= 0, low in the reference phase."""
        return floored_kl(self.encoder_logits(positions, cell), self.log_q_eps)

    def forward(self, positions: torch.Tensor, cell: torch.Tensor) -> torch.Tensor:
        return self.per_atom(positions, cell).mean()


def held_out_slice(n_frames: int, val_frac: float, test_frac: float) -> slice:
    """The per-block test (tail) split, cut as :class:`entrovamp.data.JointDataModule` cuts it."""
    n_val = int(n_frames * val_frac)
    n_test = int(n_frames * test_frac)
    n_train = n_frames - n_val - n_test
    return slice(n_train + n_val, n_frames)


def _registered_z(encoder_logits: EncoderLogits) -> np.ndarray:
    return encoder_logits.head.atomic_numbers.detach().cpu().numpy().astype(np.int64)


def encode_logits(encoder_logits: EncoderLogits, positions, boxes,
                  z: Optional[np.ndarray] = None, batch_size: int = 64,
                  device: str = "cpu") -> np.ndarray:
    """(F, N, 3), (F, 3, 3) -> (F, N_e, K) float32 logits of the headed element; non-finite refused.

    ``z=None`` runs the registered supercell (what the export runs), a ``z`` the eager ragged-N route.
    """
    enc = encoder_logits
    zt = None if z is None else torch.as_tensor(np.asarray(z)).long().to(device)
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(positions), batch_size):
            x = torch.as_tensor(np.asarray(positions[i:i + batch_size])).float().to(device)
            b = torch.as_tensor(np.asarray(boxes[i:i + batch_size])).float().to(device)
            x = x.reshape(x.shape[0], -1)
            if zt is None:
                lg = enc.head.logits(enc.encoder(x, b))[enc.symbol]
            else:
                lg = enc.head.logits_z(enc.encoder(x, b, zt), zt)[enc.symbol]
            chunks.append(lg.float().cpu().numpy())
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise RuntimeError(
            "the head emitted non-finite logits; floored_kl is only defined for finite "
            "logits and a non-finite logit is a model failure that must not be clamped")
    return out


def _route(encoder_logits: EncoderLogits, z_block: np.ndarray,
           z: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """None (buffer path) when the block IS the registered supercell, else the z to use."""
    if z is not None:
        z = np.asarray(z, dtype=np.int64)
        if not np.array_equal(z, z_block):
            raise ValueError("z does not match the block's own atomic numbers")
        return z
    return None if np.array_equal(z_block, _registered_z(encoder_logits)) else z_block


def measure_q_ref(encoder_logits: EncoderLogits, npz_path, block: int,
                  val_frac: float, test_frac: float, target_frames: int = 2000,
                  z: Optional[np.ndarray] = None, batch_size: int = 64,
                  device: str = "cpu") -> Dict[str, object]:
    """Pooled mean softmax (float64) over the held-out test frames of one joint-npz block, strided to
    about ``target_frames``. ``val_frac`` / ``test_frac`` must be the trained split."""
    d = np.load(npz_path, allow_pickle=False, mmap_mode="r")
    z_block = np.asarray(d[f"z_{block}"]).astype(np.int64)
    zuse = _route(encoder_logits, z_block, z)
    pos, box = d[f"positions_{block}"], d[f"boxes_{block}"]
    sl, step = _q_ref_slice(pos.shape[0], val_frac, test_frac, target_frames)
    lg = encode_logits(encoder_logits, pos[sl.start:sl.stop:step],
                       box[sl.start:sl.stop:step], z=zuse, batch_size=batch_size,
                       device=device)
    x = np.asarray(lg, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    p = e / e.sum(axis=-1, keepdims=True, dtype=np.float64)
    q_ref = p.reshape(-1, p.shape[-1]).mean(axis=0, dtype=np.float64)
    return {"q_ref": q_ref, "block": int(block), "route": "buffer" if zuse is None
            else "z_path", "test_slice": [int(sl.start), int(sl.stop)],
            "stride": int(step), "n_frames": int(lg.shape[0]),
            "n_atoms_headed": int(lg.shape[1])}


def anchor_logits(encoder_logits: EncoderLogits, npz_path, block: int,
                  n_frames: int = 501, batch_size: int = 64,
                  device: str = "cpu") -> Dict[str, object]:
    """Logits on the basin-anchor frames (:func:`anchor_frame_indices`), over the whole block."""
    d = np.load(npz_path, allow_pickle=False, mmap_mode="r")
    z_block = np.asarray(d[f"z_{block}"]).astype(np.int64)
    zuse = _route(encoder_logits, z_block, None)
    pos, box = d[f"positions_{block}"], d[f"boxes_{block}"]
    n_total = pos.shape[0]
    idx = anchor_frame_indices(n_total, n_frames)
    step = max(n_total // n_frames, 1)           # the stride anchor_frame_indices takes
    lg = encode_logits(encoder_logits, pos[idx], box[idx], z=zuse,
                       batch_size=batch_size, device=device)
    return {"logits": lg, "block": int(block), "route": "buffer" if zuse is None
            else "z_path", "stride": int(step), "n_frames": int(lg.shape[0]),
            "frames_covered": [int(idx[0]), int(idx[-1])], "n_total_in_block": int(n_total)}


def _q_ref_slice(n_frames: int, val_frac: float, test_frac: float,
                 target_frames: int) -> tuple:
    """``(held-out slice, stride)``: the q_ref frame rule, stated once."""
    sl = held_out_slice(n_frames, val_frac, test_frac)
    return sl, max(int(round((sl.stop - sl.start) / target_frames)), 1)


def q_ref_frame_indices(n_frames: int, val_frac: float, test_frac: float,
                        target_frames: int = 2000) -> np.ndarray:
    """The frames :func:`measure_q_ref` reads: the held-out tail, step ``max(round(len / target), 1)``."""
    sl, step = _q_ref_slice(n_frames, val_frac, test_frac, target_frames)
    return np.arange(sl.start, sl.stop, step, dtype=np.int64)


def anchor_frame_indices(n_total: int, n_frames: int = 501) -> np.ndarray:
    """The frames :func:`anchor_logits` reads: every ``n_total // n_frames``-th frame from 0."""
    step = max(n_total // n_frames, 1)
    return np.arange(0, n_total, step, dtype=np.int64)[:max(n_frames, n_total // step)]


def read_npy_header(fh) -> tuple:
    """(shape, fortran_order, dtype) of the ``.npy`` stream ``fh``, left after its header."""
    version = np.lib.format.read_magic(fh)
    if version == (1, 0):
        return np.lib.format.read_array_header_1_0(fh)
    return np.lib.format.read_array_header_2_0(fh)


def npy_header_sha256(path) -> str:
    """SHA-256 of a ``.npy`` file's magic and header (shape, dtype, order), not its data."""
    import hashlib
    with open(path, "rb") as fh:
        read_npy_header(fh)
        n = fh.tell()
        fh.seek(0)
        return hashlib.sha256(fh.read(n)).hexdigest()


class FeatureStoreError(KeyError):
    """A frame a :class:`FeatureStore` subset does not hold."""


class FeatureStore:
    """Per-atom features of one element, a memory-mapped ``block{b}_<symbol>.npy`` per npz block.

    The full store (row r is frame r) or a subset with an ``index.json`` naming each row's frame;
    :meth:`rows` takes frame indices and refuses a frame the folder does not hold.
    """

    def __init__(self, folder, symbol: str):
        import json
        self.folder = Path(folder)
        self.symbol = str(symbol)
        idx = self.folder / "index.json"
        self.index = json.loads(idx.read_text()) if idx.is_file() else None
        if self.index is not None and self.index.get("symbol", self.symbol) != self.symbol:
            raise ValueError(f"{idx} holds {self.index['symbol']} features, not {self.symbol}")
        self._arrays: Dict[int, np.ndarray] = {}
        self._row_of: Dict[int, Dict[int, int]] = {}

    def array(self, block: int) -> np.ndarray:
        b = int(block)
        if b not in self._arrays:
            path = self.folder / f"block{b}_{self.symbol}.npy"
            if not path.is_file():
                raise FileNotFoundError(f"no feature file for block {b}: {path}")
            arr = np.load(path, mmap_mode="r")
            if self.index is not None:
                rec = self.index["blocks"][str(b)]
                frames = [int(f) for f in rec["frames"]]
                if arr.shape[0] != len(frames):
                    raise ValueError(f"{path.name} has {arr.shape[0]} rows, index.json "
                                     f"names {len(frames)} frames")
                self._row_of[b] = {f: r for r, f in enumerate(frames)}
            self._arrays[b] = arr
        return self._arrays[b]

    def n_frames(self, block: int) -> int:
        """Frames in the whole block (not rows in the file, for a subset)."""
        arr = self.array(block)
        if self.index is None:
            return int(arr.shape[0])
        return int(self.index["blocks"][str(int(block))]["n_frames_in_block"])

    def rows(self, block: int, frames) -> np.ndarray:
        """The stored features of ``frames`` (F,) -> (F, N, D), the stored dtype."""
        arr = self.array(block)
        frames = np.asarray(frames, dtype=np.int64)
        if self.index is None:
            return np.asarray(arr[frames])
        row_of = self._row_of[int(block)]
        missing = [int(f) for f in frames if int(f) not in row_of]
        if missing:
            raise FeatureStoreError(
                f"the feature subset {self.folder.name} does not hold frames "
                f"{missing[:5]}{'...' if len(missing) > 5 else ''} of block "
                f"{block} (cut for another split or stride?)")
        return np.asarray(arr[np.array([row_of[int(f)] for f in frames], dtype=np.int64)])


def feature_logits(head: nn.Module, store: FeatureStore, block: int, frames,
                   batch_size: int = 64, device: str = "cpu") -> np.ndarray:
    """(F,) frames of one block -> (F, N, K) float64 logits of a float64 copy of ``head``."""
    import copy
    h = copy.deepcopy(head).to(device=device, dtype=torch.float64).eval()
    frames = np.asarray(frames, dtype=np.int64)
    chunks: List[np.ndarray] = []
    with torch.no_grad():
        for i in range(0, len(frames), batch_size):
            x = torch.as_tensor(store.rows(block, frames[i:i + batch_size]))
            chunks.append(h(x.to(device=device, dtype=torch.float64)).cpu().numpy())
    out = np.concatenate(chunks, axis=0)
    if not np.isfinite(out).all():
        raise RuntimeError(
            "the head emitted non-finite logits; floored_kl is only defined for finite "
            "logits and a non-finite logit is a model failure that must not be clamped")
    return out


def pooled_softmax(logits: np.ndarray) -> np.ndarray:
    """(F, N, K) logits -> (K,) float64 mean softmax over every (frame, atom) cell."""
    x = np.asarray(logits, dtype=np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    p = e / e.sum(axis=-1, keepdims=True, dtype=np.float64)
    return p.reshape(-1, p.shape[-1]).mean(axis=0, dtype=np.float64)


def measure_q_ref_features(head: nn.Module, store: FeatureStore, block: int,
                           val_frac: float, test_frac: float, target_frames: int = 2000,
                           batch_size: int = 64, device: str = "cpu") -> Dict[str, object]:
    """:func:`measure_q_ref` with the logits of a feature head on stored features."""
    n = store.n_frames(block)
    idx = q_ref_frame_indices(n, val_frac, test_frac, target_frames)
    sl = held_out_slice(n, val_frac, test_frac)
    lg = feature_logits(head, store, block, idx, batch_size=batch_size, device=device)
    return {"q_ref": pooled_softmax(lg), "block": int(block), "route": "features",
            "test_slice": [int(sl.start), int(sl.stop)],
            "stride": int(idx[1] - idx[0]) if len(idx) > 1 else 1,
            "n_frames": int(lg.shape[0]), "n_atoms_headed": int(lg.shape[1])}


def anchor_logits_features(head: nn.Module, store: FeatureStore, block: int,
                           n_frames: int = 501, batch_size: int = 64,
                           device: str = "cpu") -> Dict[str, object]:
    """:func:`anchor_logits` with the logits of a feature head on stored features."""
    n_total = store.n_frames(block)
    idx = anchor_frame_indices(n_total, n_frames)
    lg = feature_logits(head, store, block, idx, batch_size=batch_size, device=device)
    return {"logits": lg, "block": int(block), "route": "features",
            "stride": int(max(n_total // n_frames, 1)), "n_frames": int(lg.shape[0]),
            "frames_covered": [int(idx[0]), int(idx[-1])], "n_total_in_block": int(n_total)}


def basin_anchors(logits: np.ndarray, log_q_eps: Dict[str, torch.Tensor]) -> Dict[str, dict]:
    """Per CV of ``log_q_eps``: mean, sd (ddof 1) and sem of the per-frame CV over (F, N_e, K) ``logits``."""
    lg = torch.as_tensor(logits, dtype=torch.float64)
    out = {}
    for name, lq in log_q_eps.items():
        frame = floored_kl(lg, lq).mean(dim=-1).numpy()
        sd = float(frame.std(ddof=1))
        out[name] = {"mean": float(frame.mean()), "sd": sd,
                     "sem": float(sd / math.sqrt(len(frame)))}
    return out


def _checkpoint_classes(ckpt_path) -> Optional[List[List[int]]]:
    """The class blocks the checkpoint was trained with (``state_partition`` counts or
    ``loss.phase_partition`` lists), or None."""
    hp = torch.load(ckpt_path, map_location="cpu", weights_only=False).get(
        "hyper_parameters", {})
    counts = hp.get("state_partition")
    if counts is not None:
        out, start = [], 0
        for n in counts:
            out.append(list(range(start, start + int(n))))
            start += int(n)
        return out
    lists = (hp.get("loss") or {}).get("phase_partition")
    return None if lists is None else [[int(s) for s in c] for c in lists]


def build_floored_kl_cv(ckpt, symbol: str, ref_states: Sequence[int], q_ref,
                        eps: float, device: str = "cpu") -> FlooredKLCV:
    """Trained joint checkpoint -> frozen float64 :class:`FlooredKLCV`, ready to export.

    ``ref_states`` must be one of the checkpoint's class blocks when it records them.
    """
    enc = load_encoder_logits(ckpt, symbol=symbol, device=device)
    k = int(enc.head.num_states_per_element[symbol])
    q = torch.as_tensor(np.asarray(q_ref, dtype=np.float64), dtype=torch.float64)
    ref = [int(s) for s in ref_states]
    if q.numel() != k:
        raise ValueError(f"q_ref has {q.numel()} entries, the {symbol} head has K = {k}")
    if not ref or min(ref) < 0 or max(ref) >= q.numel() or len(set(ref)) != len(ref):
        raise ValueError(f"ref_states {ref} are not distinct states of a K = {q.numel()} head")
    classes = _checkpoint_classes(ckpt)
    if classes is not None and sorted(ref) not in [sorted(c) for c in classes]:
        raise ValueError(f"ref_states {ref} is not one of the checkpoint's class blocks "
                         f"{classes}; the CV would floor a block that is no class")
    log_q_eps = build_log_q_eps(q, torch.tensor(ref), eps)
    cv = FlooredKLCV(enc, log_q_eps, eps, ref, symbol=symbol)
    cv = cv.double().to(device).eval()
    for p in cv.parameters():
        p.requires_grad_(False)
    return cv
