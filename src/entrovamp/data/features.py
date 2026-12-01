"""Joint training data from precomputed per-atom features (memory-mapped ``block{b}_<El>.npy`` files).

Split and batched as :class:`~entrovamp.data.JointDataModule`; a sub-batch is ``(f_t, f_lag)``
float32 (B, N, F). Nothing here computes features.
"""
from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from ..models.head import _symbol_for
from .datamodule import JointDataModule


class FeaturePairs(Dataset):
    """``(f_t, f_{t+lag})`` float32 pairs inside one frame range of a memory-mapped (F, N, F_dim) array."""

    def __init__(self, data: np.ndarray, lag: int):
        self.data, self.lag = data, int(lag)

    def __len__(self) -> int:
        return max(0, len(self.data) - self.lag)

    def __getitem__(self, i: int):
        if not 0 <= i < len(self):
            raise IndexError(i)
        return (torch.from_numpy(np.array(self.data[i], dtype=np.float32)),
                torch.from_numpy(np.array(self.data[i + self.lag], dtype=np.float32)))


class FeatureJointDataModule(JointDataModule):
    """Per-block stored features of one element (``element_z``), split and paired as :class:`JointDataModule`.

    From ``npz_path`` only ``lengths``, ``phase``, ``z_{b}`` and ``block_names`` are read; each feature
    file is (``lengths[b]``, atoms of ``element_z`` in ``z_{b}`` order, F). ``lag`` in frames,
    ``batch_size`` per block; batches are dicts ``{block: (f_t, f_lag)}``.
    """

    def __init__(self, npz_path, features_dir, lag: int, batch_size: int,
                 val_frac: float, test_frac: float, element_z: int,
                 num_workers: int = 0, max_frames: int | None = None):
        super().__init__(npz_path, lag=lag, batch_size=batch_size,
                         num_workers=num_workers, val_frac=val_frac,
                         test_frac=test_frac, use_pbc=False)
        self.features_dir = Path(features_dir)
        self.element_z = int(element_z)
        self.symbol = _symbol_for(self.element_z)
        self.max_frames = None if max_frames is None else int(max_frames)
        self.features: dict[int, np.ndarray] = {}
        self.split_ranges: dict[int, dict[str, tuple[int, int]]] = {}
        self.feature_dim: int | None = None

    def feature_file(self, block: int) -> Path:
        return self.features_dir / f"block{block}_{self.symbol}.npy"

    def setup(self, stage=None):
        if self.datasets_train:
            return
        with np.load(self.npz_path) as npz:
            files = set(npz.files)
            for key in ("lengths", "phase"):
                if key not in files:
                    raise KeyError(f"{self.npz_path} is missing required key '{key}'")
            lengths = [int(v) for v in np.asarray(npz["lengths"]).ravel()]
            phase = [int(p) for p in np.asarray(npz["phase"]).ravel()]
            if len(phase) != len(lengths):
                raise ValueError(
                    f"'phase' has {len(phase)} entries but 'lengths' declares "
                    f"{len(lengths)} blocks; one phase code PER BLOCK is expected")
            if "block_names" in files:
                self.block_names = [str(n) for n in np.asarray(npz["block_names"]).ravel()]
            zs = []
            for b in range(len(lengths)):
                if f"z_{b}" not in files:
                    raise KeyError(f"{self.npz_path} is missing key 'z_{b}'")
                zs.append(np.asarray(npz[f"z_{b}"], dtype=np.int64).ravel())
        self._refuse_repeated_codes(phase)
        self.phase_by_block = phase
        for b, (F_b, z) in enumerate(zip(lengths, zs)):
            path = self.feature_file(b)
            if not path.is_file():
                raise FileNotFoundError(f"block {b}: no feature file {path}")
            arr = np.load(path, mmap_mode="r")
            n_el = int((z == self.element_z).sum())
            if arr.ndim != 3:
                raise ValueError(f"{path} must be (frames, atoms, features), got {arr.shape}")
            if arr.shape[0] != F_b:
                raise ValueError(f"{path} has {arr.shape[0]} frames but the npz's "
                                 f"lengths[{b}] is {F_b}")
            if arr.shape[1] != n_el:
                raise ValueError(f"{path} has {arr.shape[1]} rows but z_{b} has {n_el} "
                                 f"atoms of Z={self.element_z}")
            if self.feature_dim is None:
                self.feature_dim = int(arr.shape[2])
            elif arr.shape[2] != self.feature_dim:
                raise ValueError(f"{path} has {arr.shape[2]} features, block 0 has "
                                 f"{self.feature_dim}")
            if self.max_frames is not None:
                arr = arr[:self.max_frames]
            self._add_feature_block(b, arr)
        logging.info(f"Feature data: {self.n_blocks()} blocks, {self.symbol} rows "
                     f"{self.n_atoms_by_block}, F={self.feature_dim}, "
                     f"phase codes {self.phase_by_block}, lag={self.lag}")

    def _add_feature_block(self, b: int, arr: np.ndarray) -> None:
        F_b, N_b = int(arr.shape[0]), int(arr.shape[1])
        self.features[b] = arr
        self.z_by_block[b] = torch.full((N_b,), self.element_z, dtype=torch.long)
        self.n_atoms_by_block[b] = N_b
        ranges = self._split_ranges(b, F_b)            # JointDataModule's own rule
        self.split_ranges[b] = ranges
        for name, (s, e) in ranges.items():
            if e - s > 0:
                getattr(self, f"datasets_{name}")[b] = FeaturePairs(arr[s:e], self.lag)

    def feature_stats(self, split: str = "train", chunk: int = 128
                      ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-channel mean and population sd (ddof 0) over ``split``, all blocks pooled.

        One streaming pass, ``chunk`` frames at a time (Chan et al. merge), float64 accumulation,
        float32 result.
        """
        if not self.split_ranges:
            raise RuntimeError("call setup() first")
        d = int(self.feature_dim)
        n = 0
        mean = torch.zeros(d, dtype=torch.float64)
        m2 = torch.zeros(d, dtype=torch.float64)
        for b in sorted(self.features):
            a = self.features[b]
            s, e = self.split_ranges[b][split]
            for i in range(s, e, chunk):
                x = torch.from_numpy(np.array(a[i:min(i + chunk, e)]))
                x = x.double().reshape(-1, d)
                nb = x.shape[0]
                mb = x.mean(0)
                m2b = ((x - mb) ** 2).sum(0)
                delta = mb - mean
                tot = n + nb
                mean = mean + delta * (nb / tot)
                m2 = m2 + m2b + delta ** 2 * (n * nb / tot)
                n = tot
        if n == 0:
            raise ValueError(f"split '{split}' holds no frames")
        sd = torch.sqrt(m2 / n)
        return mean.float(), sd.float()
