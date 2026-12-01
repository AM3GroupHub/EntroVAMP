"""MD trajectory loading, time-lagged batching, and cached encodings.

Training input: :func:`parse_lammps_dump`, :class:`TimeLaggedDataModule`, :class:`JointDataModule`,
:class:`FeatureJointDataModule`. Analysis input: :class:`EncodeCache` (what a trained model wrote)
and :func:`select_window`.
"""

from .chunks import (LammpsFrameStream, OutOfOrderFrames, RecordFilter,
                     count_lammps_frames, dump_types, parse_lammps_chunks)
from .encode_cache import EncodeCache
from .lammps_dump import parse_lammps_dump
from .md_runs import MdRun, find_md_root, read_md_run
from .traj_cache import write_traj_npz
from .windows import select_window

__all__ = [
    "EncodeCache",
    "FeatureJointDataModule",
    "FeaturePairs",
    "JointDataModule",
    "LammpsFrameStream",
    "MdRun",
    "OutOfOrderFrames",
    "RecordFilter",
    "count_lammps_frames",
    "TimeLaggedDataModule",
    "TimeLaggedDataset",
    "dump_types",
    "find_md_root",
    "load_xyz_trajectories",
    "parse_lammps_chunks",
    "parse_lammps_dump",
    "read_md_run",
    "select_window",
    "write_traj_npz",
]

#: The torch / lightning half, resolved on first use (PEP 562), so that readers of manifests,
#: dumps and encode caches do not import torch.
_LAZY = {"TimeLaggedDataset": ".dataset", "load_xyz_trajectories": ".dataset",
         "JointDataModule": ".datamodule", "TimeLaggedDataModule": ".datamodule",
         "FeatureJointDataModule": ".features", "FeaturePairs": ".features"}


def __getattr__(name: str):
    if name in _LAZY:
        import importlib
        return getattr(importlib.import_module(_LAZY[name], __name__), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(__all__) | set(globals()))
