"""select_window is the equilibration discard; its arithmetic is load-bearing."""
import numpy as np

from entrovamp.data import select_window


def test_default_drops_first_30_percent():
    sl = select_window(1000)
    assert sl.start == 300 and sl.stop == 1000 and (sl.step in (1, None))


def test_stride_is_respected():
    sl = select_window(1000, start_frac=0.5, stride=4)
    assert sl.start == 500 and sl.step == 4


def test_selection_matches_the_source_index_array():
    """Same frames as the source's np.arange(lo, n, stride), now as a slice."""
    frames = np.arange(100)
    assert list(frames[select_window(100, start_frac=0.3, stride=1)]) == list(range(30, 100))
    assert list(frames[select_window(100, start_frac=0.5, stride=10)]) == [50, 60, 70, 80, 90]


def test_a_negative_start_frac_is_rejected_not_reinterpreted():
    """It used to keep the LAST 10%: the exact opposite of discarding equilibration.

    `int(-0.1 * 1000)` is -100, and `slice(-100, 1000)` is the final hundred frames.
    Nothing raised and nothing looked wrong -- an entropy quoted on the unequilibrated
    tail instead of the equilibrated remainder. `skip_frames` was already validated;
    the fraction was not.
    """
    import pytest

    with pytest.raises(ValueError, match="start_frac"):
        select_window(1000, start_frac=-0.1)
    with pytest.raises(ValueError, match="start_frac"):
        select_window(1000, start_frac=1.0)
    with pytest.raises(ValueError, match="start_frac"):
        select_window(1000, start_frac=2.5)
    # the boundary that IS meaningful: keep everything
    assert select_window(1000, start_frac=0.0).start == 0
    # and skip_frames still wins, so an explicit count is never blocked by the fraction
    assert select_window(1000, start_frac=0.0, skip_frames=400).start == 400
