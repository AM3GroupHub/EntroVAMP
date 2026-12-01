"""Analysis-window selection: the leading, unequilibrated part of a trajectory is discarded.

The discarded part is the experiment's stated choice (in its YAML), not detected per run.
"""
from __future__ import annotations


def select_window(n_frames: int, start_frac: float = 0.3, stride: int = 1,
                  skip_frames: int | None = None) -> slice:
    """The analysis window ``slice(lo, n_frames, stride)`` over frame indices.

    ``lo`` is ``skip_frames`` when given (use it when the protocol cuts a fixed time from runs of
    different length), else ``int(start_frac * n_frames)`` with ``start_frac`` in [0, 1).
    """
    if skip_frames is not None:
        lo = int(skip_frames)
        if not 0 <= lo < n_frames:
            raise ValueError(
                f"skip_frames={lo} must be within 0..{n_frames - 1}; a cut longer "
                f"than the trajectory leaves no analysis window")
    else:
        start_frac = float(start_frac)
        if not 0.0 <= start_frac < 1.0:
            raise ValueError(
                f"start_frac={start_frac} must be within [0, 1); a negative fraction "
                f"indexes from the END, so select_window({n_frames}, "
                f"start_frac=-0.1) would keep the LAST 10% of the trajectory -- the "
                f"exact opposite of discarding equilibration -- and report nothing "
                f"wrong, while 1.0 or more leaves no analysis window at all")
        lo = int(start_frac * n_frames)
    return slice(lo, n_frames, int(stride))
