"""Lightning datamodules for time-lagged supercell trajectories.

:class:`TimeLaggedDataModule` splits each trajectory by ``split_mode``: ``'time'`` (head train, then val,
tail test; no shared frames) or ``'random'`` (all lag pairs shuffled; a frame can sit in train and val).
:class:`JointDataModule` reads a joint npz of phase blocks for joint (phase-supervised) training.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
from lightning import LightningDataModule
from lightning.pytorch.utilities.combined_loader import CombinedLoader
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

from .dataset import TimeLaggedDataset, load_xyz_trajectories


class _BlockLabelled(Dataset):
    """A block's :class:`TimeLaggedDataset` whose ``traj_id`` is the block index (its phase class)."""

    def __init__(self, ds: TimeLaggedDataset, block: int):
        self.ds, self.block = ds, torch.tensor(int(block), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, idx):
        x, x_lag, _, box, box_lag = self.ds[idx]
        return x, x_lag, self.block, box, box_lag


class TimeLaggedDataModule(LightningDataModule):
    """Per-site VAMPnet datamodule over trajectory files (``lag`` in frames).

    ``val_ratio`` > 0 makes the tail ``1 - train_ratio - val_ratio`` a held-out test split; 0 calls
    the whole tail 'val'. ``seed`` is used by ``split_mode='random'``; ``use_pbc=False`` gives zero boxes.
    """

    def __init__(
        self,
        data_root: str,
        xyz_files: list,
        lag: int = 1,
        train_ratio: float = 0.8,
        val_ratio: float = 0.0,
        batch_size: int = 256,
        num_workers: int = 4,
        seed: int = 42,
        split_mode: str = "time",
        use_pbc: bool = True,
        type_map: dict | None = None,
        max_frames_per_file: int | None = None,
        contiguous: bool = False,
        cache_dir: str | None = None,
    ):
        super().__init__()
        self.save_hyperparameters()
        if train_ratio < 0 or val_ratio < 0 or (train_ratio + val_ratio) > 1.0 + 1e-9:
            raise ValueError(
                f"need train_ratio, val_ratio >= 0 and train_ratio + val_ratio <= 1, "
                f"got train_ratio={train_ratio}, val_ratio={val_ratio}"
            )
        self.data_root = data_root
        self.xyz_files = xyz_files
        self.train_ratio = train_ratio
        self.val_ratio = val_ratio
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.seed = seed
        if split_mode not in ("time", "random"):
            raise ValueError(f"split_mode must be 'time' or 'random', got {split_mode!r}")
        self.split_mode = split_mode
        self.use_pbc = use_pbc
        self.type_map = type_map
        self.max_frames_per_file = max_frames_per_file
        self.contiguous = contiguous
        self.cache_dir = cache_dir

        self.lag = lag

        self.datasets: dict = {}
        self.atomic_numbers = None
        self.n_atoms = None
        self.box_mean = None   # mean (3, 3) lattice cell across frames, diagnostic
        self.traj_lengths = None

    def _load_data(self):
        positions, atomic_numbers, boxes, traj_lengths = load_xyz_trajectories(
            self.data_root, self.xyz_files,
            type_map=self.type_map,
            max_frames_per_file=self.max_frames_per_file,
            contiguous=self.contiguous,
            cache_dir=self.cache_dir,
        )
        self.atomic_numbers = atomic_numbers
        self.n_atoms = len(atomic_numbers)
        self.box_mean = boxes.mean(axis=0)
        if not self.use_pbc:
            boxes = None
        return positions, boxes, traj_lengths

    def setup(self, stage=None):
        if self.datasets:
            return

        data, boxes, traj_lengths = self._load_data()
        self.traj_lengths = [int(n) for n in traj_lengths]   # frames per trajectory file

        three_way = self.val_ratio > 0.0

        if self.split_mode == "time":
            offsets = np.cumsum([0] + list(traj_lengths))
            buckets = {name: {"parts": [], "boxes": [], "lengths": []}
                       for name in ("train", "val", "test")}
            for ti, length in enumerate(traj_lengths):
                start = offsets[ti]
                n_train = int(length * self.train_ratio)
                if three_way:
                    n_val = int(length * self.val_ratio)
                    n_test = length - n_train - n_val
                else:
                    n_val = length - n_train
                    n_test = 0
                seg_specs = [
                    ("train", start, start + n_train, n_train),
                    ("val", start + n_train, start + n_train + n_val, n_val),
                    ("test", start + n_train + n_val,
                     start + n_train + n_val + n_test, n_test),
                ]
                for name, s, e, n in seg_specs:
                    if n <= 0:
                        continue
                    buckets[name]["parts"].append(data[s:e])
                    buckets[name]["lengths"].append(n)
                    if boxes is not None:
                        buckets[name]["boxes"].append(boxes[s:e])

            for split_name in ("train", "val", "test"):
                b = buckets[split_name]
                if len(b["parts"]) == 0:
                    continue
                split_data = np.concatenate(b["parts"], axis=0)
                split_boxes = (np.concatenate(b["boxes"], axis=0)
                               if b["boxes"] else None)
                self.datasets[split_name] = TimeLaggedDataset(
                    split_data, b["lengths"], lag=self.lag, boxes=split_boxes,
                )

        else:  # random
            full_ds = TimeLaggedDataset(data, traj_lengths, lag=self.lag, boxes=boxes)
            n_pairs = len(full_ds)
            rng = np.random.default_rng(self.seed)
            perm = rng.permutation(n_pairs)
            n_train = int(n_pairs * self.train_ratio)
            n_val = int(n_pairs * self.val_ratio) if three_way else n_pairs - n_train
            n_test = n_pairs - n_train - n_val

            self.datasets["train"] = Subset(full_ds, perm[:n_train].tolist())
            if n_val > 0:
                self.datasets["val"] = Subset(
                    full_ds, perm[n_train:n_train + n_val].tolist())
            if n_test > 0:
                self.datasets["test"] = Subset(
                    full_ds, perm[n_train + n_val:].tolist())

        logging.info(
            f"Data: {data.shape[0]} total frames, {len(traj_lengths)} trajectories, "
            f"{self.n_atoms} atoms, lag={self.lag}, split_mode={self.split_mode}, "
            f"use_pbc={self.use_pbc}"
        )
        for name, ds in self.datasets.items():
            logging.info(f"  {name}: {len(ds)} valid pairs")

    def get_atomic_numbers(self) -> torch.Tensor:
        """Atomic numbers as a tensor (available after :meth:`setup`)."""
        return torch.tensor(self.atomic_numbers, dtype=torch.long)

    def get_box_mean(self) -> np.ndarray:
        """Mean (3, 3) lattice cell across all frames (diagnostic only)."""
        return self.box_mean

    def train_dataloader(self):
        return DataLoader(
            self.datasets["train"],
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def val_dataloader(self):
        if "val" not in self.datasets:
            return None
        return DataLoader(
            self.datasets["val"],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )

    def test_dataloader(self):
        if "test" not in self.datasets:
            return None
        return DataLoader(
            self.datasets["test"],
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )


class JointDataModule(LightningDataModule):
    """Per-block time-lagged datamodule over a joint npz; batches are ``{block: sub_batch}``.

    Keys per block b: ``positions_{b}`` (F_b, N_b, 3), ``boxes_{b}`` (F_b, 3, 3), ``z_{b}`` (N_b,); and
    ``phase`` (one code per block, the block's class), ``lengths``, optional ``block_names``. The older
    equal-N layout (one ``positions``, ``boxes``, ``atomic_numbers``, per-frame ``phase``) is read as the
    same blocks. A pair never crosses a block. Train cycles shorter blocks (``max_size_cycle``); val and
    test do not (``max_size``: an exhausted block yields None). Per block, val and test are the
    ``int()``-truncated ``val_frac`` / ``test_frac`` and train the rest; ``batch_size`` is per block.
    ``mix_blocks=True`` (for ``loss.vamp2: pooled``) yields tuple batches ``(x, x_lag, block, box,
    box_lag)`` of ``batch_size`` pairs from the union of the blocks, which must share one supercell.
    Iterated by hand, the ``CombinedLoader`` yields ``(batch_dict, batch_idx, dataloader_idx)``.
    """

    def __init__(self, npz_path, lag: int = 30, batch_size: int = 32,
                 num_workers: int = 4, val_frac: float = 0.15,
                 test_frac: float = 0.15, use_pbc: bool = True,
                 mix_blocks: bool = False):
        super().__init__()
        if val_frac < 0 or test_frac < 0 or (val_frac + test_frac) >= 1.0:
            raise ValueError(
                f"need val_frac, test_frac >= 0 and val_frac + test_frac < 1, "
                f"got val_frac={val_frac}, test_frac={test_frac}")
        if lag < 1:
            raise ValueError(f"lag must be >= 1, got {lag}")
        self.npz_path = str(npz_path)
        self.lag, self.batch_size, self.num_workers = int(lag), int(batch_size), int(num_workers)
        self.val_frac, self.test_frac = float(val_frac), float(test_frac)
        self.use_pbc = bool(use_pbc)
        self.mix_blocks = bool(mix_blocks)
        self.z_by_block: dict[int, torch.Tensor] = {}
        self.phase_by_block: list[int] = []
        self.block_names: list[str] | None = None
        self.n_atoms_by_block: dict[int, int] = {}
        self.box_mean_by_block: dict[int, np.ndarray] = {}
        self.datasets_train: dict[int, TimeLaggedDataset] = {}
        self.datasets_val: dict[int, TimeLaggedDataset] = {}
        self.datasets_test: dict[int, TimeLaggedDataset] = {}

    def setup(self, stage=None):
        if self.datasets_train:
            return
        with np.load(self.npz_path) as npz:
            files = set(npz.files)
            for key in ("lengths", "phase"):
                if key not in files:
                    raise KeyError(f"{self.npz_path} is missing required key '{key}'")
            lengths = [int(v) for v in np.asarray(npz["lengths"]).ravel()]
            if "block_names" in files:
                names = [str(n) for n in np.asarray(npz["block_names"]).ravel()]
                if len(names) != len(lengths):
                    raise ValueError(
                        f"'block_names' has {len(names)} entries but 'lengths' declares "
                        f"{len(lengths)} blocks")
                self.block_names = names
            if "positions_0" not in files and "positions" in files:
                blocks = self._concatenated_blocks(npz, lengths)
            else:
                blocks = self._per_block_blocks(npz, files, lengths)
            for b, (flat, boxes, z) in enumerate(blocks):
                self._add_block(b, flat, boxes, z)
                del flat, boxes
        if self.mix_blocks:
            self._require_one_supercell()
        logging.info(
            f"Joint data: {self.n_blocks()} blocks, atoms {self.n_atoms_by_block}, "
            f"phase codes {self.phase_by_block}, lag={self.lag}")

    def _per_block_blocks(self, npz, files, lengths):
        """The ragged layout, one block at a time (a joint npz can run to gigabytes)."""
        n_blocks = len(lengths)
        phase = np.asarray(npz["phase"]).ravel()
        if phase.shape[0] != n_blocks:
            raise ValueError(
                f"'phase' has {phase.shape[0]} entries but 'lengths' declares "
                f"{n_blocks} blocks; this datamodule expects ONE phase code PER BLOCK "
                f"(not per frame)")
        self._refuse_repeated_codes([int(p) for p in phase])
        self.phase_by_block = [int(p) for p in phase]
        for b in range(n_blocks):
            missing = [k for k in (f"positions_{b}", f"boxes_{b}", f"z_{b}")
                       if k not in files]
            if missing:
                raise KeyError(f"{self.npz_path} is missing key(s) {missing} for block {b}")
            pos = np.asarray(npz[f"positions_{b}"], dtype=np.float32)
            if pos.ndim != 3 or pos.shape[2] != 3:
                raise ValueError(f"positions_{b} must be (F, N, 3), got {pos.shape}")
            if pos.shape[0] != lengths[b]:
                raise ValueError(
                    f"positions_{b} has {pos.shape[0]} frames but lengths[{b}] = {lengths[b]}")
            boxes = np.asarray(npz[f"boxes_{b}"], dtype=np.float32)
            z = np.asarray(npz[f"z_{b}"], dtype=np.int64).ravel()
            yield pos, boxes, z

    def _concatenated_blocks(self, npz, lengths):
        """The equal-N layout cut into blocks by ``lengths``; the per-frame phase is constant per block."""
        for key in ("boxes", "atomic_numbers"):
            if key not in npz.files:
                raise KeyError(f"{self.npz_path} has 'positions' but no '{key}'")
        pos = np.asarray(npz["positions"], dtype=np.float32)
        boxes = np.asarray(npz["boxes"], dtype=np.float32)
        z = np.asarray(npz["atomic_numbers"], dtype=np.int64).ravel()
        phase = np.asarray(npz["phase"]).ravel()
        total = sum(lengths)
        if phase.shape[0] != total:
            raise ValueError(
                f"{self.npz_path} has the concatenated equal-N layout (one 'positions', "
                f"no 'positions_0'), where 'phase' is PER FRAME: {total} entries, the "
                f"sum of 'lengths' {lengths}. It has {phase.shape[0]}. A per-block "
                f"'phase' belongs with the per-block keys positions_{{b}} / boxes_{{b}} "
                f"/ z_{{b}}.")
        if pos.shape[0] != total:
            raise ValueError(
                f"'positions' has {pos.shape[0]} frames but 'lengths' {lengths} sums "
                f"to {total}")
        pos = pos.reshape(total, -1, 3)
        offsets = np.cumsum([0] + lengths)
        codes = []
        for b in range(len(lengths)):
            s, e = int(offsets[b]), int(offsets[b + 1])
            block_codes = np.unique(phase[s:e])
            if block_codes.size != 1:
                raise ValueError(
                    f"block {b} (frames {s}..{e - 1}) mixes phase codes "
                    f"{block_codes.tolist()}; a block holds one phase")
            codes.append(int(block_codes[0]))
        self._refuse_repeated_codes(codes)
        self.phase_by_block = codes
        for b in range(len(lengths)):
            s, e = int(offsets[b]), int(offsets[b + 1])
            yield pos[s:e], boxes[s:e], z

    def _refuse_repeated_codes(self, codes: list[int]) -> None:
        """Refuse a phase code carried by two blocks (a block's code is its class)."""
        seen = [c for i, c in enumerate(codes) if c in codes[:i]]
        if seen:
            raise ValueError(
                f"{self.npz_path}: blocks carry phase codes {codes}, code(s) "
                f"{sorted(set(seen))} repeated. A block's code is its class, one block "
                f"per class (with a system.yaml the codes must be 0..n-1), so a repeat is "
                f"either a mislabelled file or two trajectories of one phase, which this "
                f"format does not express. Do NOT merge two such blocks into one: a block "
                f"is one contiguous trajectory segment, and lag pairs would cross the "
                f"join.")

    def _split_ranges(self, b: int, n_frames: int) -> dict[str, tuple[int, int]]:
        """Block ``b``'s ``{split: (start, stop)}``, head train / middle val / tail test.

        Shared with :class:`FeatureJointDataModule`; a non-empty split no longer than the lag is refused.
        """
        n_val, n_test = int(n_frames * self.val_frac), int(n_frames * self.test_frac)
        n_train = n_frames - n_val - n_test
        ranges = {"train": (0, n_train), "val": (n_train, n_train + n_val),
                  "test": (n_train + n_val, n_frames)}
        for name, (s, e) in ranges.items():
            if 0 < e - s <= self.lag:
                raise ValueError(
                    f"block {b} split '{name}' holds {e - s} frames, <= lag={self.lag}; "
                    f"it would yield zero pairs. Lower the lag or the fractions.")
        return ranges

    def _add_block(self, b: int, pos: np.ndarray, boxes: np.ndarray, z: np.ndarray) -> None:
        """Validate one block and split it head / middle / tail into datasets."""
        F_b, N_b, _ = pos.shape
        flat = np.ascontiguousarray(pos.reshape(F_b, N_b * 3))
        boxes = np.ascontiguousarray(boxes)
        if boxes.shape != (F_b, 3, 3):
            raise ValueError(f"block {b} boxes must be ({F_b}, 3, 3), got {boxes.shape}")
        if z.shape[0] != N_b:
            raise ValueError(
                f"block {b} has {z.shape[0]} atomic numbers but positions imply {N_b} atoms")
        self.z_by_block[b] = torch.from_numpy(np.ascontiguousarray(z)).long()
        self.n_atoms_by_block[b] = int(N_b)
        self.box_mean_by_block[b] = boxes.mean(axis=0)

        for name, (s, e) in self._split_ranges(b, F_b).items():
            n = e - s
            if n <= 0:
                continue
            ds = TimeLaggedDataset(
                flat[s:e], [n], lag=self.lag,
                boxes=boxes[s:e] if self.use_pbc else None)
            getattr(self, f"datasets_{name}")[b] = ds

    def _require_one_supercell(self) -> None:
        """``mix_blocks``: every block must be block 0's supercell (a tuple batch has one)."""
        counts = {b: self.n_atoms_by_block[b] for b in sorted(self.n_atoms_by_block)}
        if len(set(counts.values())) > 1:
            raise ValueError(
                f"{self.npz_path}: mix_blocks needs equal atom counts across blocks, a "
                f"mixed tuple batch holding one supercell; the blocks have {counts} "
                f"atoms. Ragged blocks train per block (mix_blocks: false).")
        z0 = self.z_by_block[0]
        other = [b for b, z in self.z_by_block.items() if not torch.equal(z, z0)]
        if other:
            raise ValueError(
                f"{self.npz_path}: mix_blocks needs every block to carry block 0's "
                f"atomic numbers in block 0's order; block(s) {other} differ")

    def _mixed_loader(self, split: str, shuffle: bool) -> DataLoader:
        """One loader over the union of the blocks' ``split`` pairs, ``traj_id`` = block."""
        dsets = getattr(self, f"datasets_{split}")
        union = ConcatDataset([_BlockLabelled(dsets[b], b) for b in sorted(dsets)])
        return DataLoader(union, batch_size=self.batch_size, shuffle=shuffle,
                          num_workers=self.num_workers, pin_memory=True,
                          persistent_workers=self.num_workers > 0)

    def _loaders(self, split: str, shuffle: bool, mode: str):
        dsets = getattr(self, f"datasets_{split}")
        if not dsets:
            raise RuntimeError(
                f"no '{split}' datasets; call setup() first (or the split is empty)")
        if self.mix_blocks:
            return self._mixed_loader(split, shuffle)
        loaders = {b: DataLoader(ds, batch_size=self.batch_size, shuffle=shuffle,
                                 num_workers=self.num_workers, drop_last=shuffle,
                                 pin_memory=True,
                                 persistent_workers=self.num_workers > 0)
                   for b, ds in dsets.items()}
        return CombinedLoader(loaders, mode=mode)

    def train_dataloader(self):
        return self._loaders("train", True, "max_size_cycle")

    def val_dataloader(self):
        return self._loaders("val", False, "max_size")

    def test_dataloader(self):
        return self._loaders("test", False, "max_size")

    def get_z(self, block: int) -> torch.Tensor:
        """Atomic numbers for ``block`` -- pass alongside ``batch[block]``."""
        return self.z_by_block[block]

    def get_atomic_numbers(self) -> torch.Tensor:
        """Block 0's supercell: the one the model registers and the export uses."""
        return self.z_by_block[0]

    def n_blocks(self) -> int:
        return len(self.phase_by_block)
