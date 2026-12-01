"""experiments/es_agi/analysis/cameras.py: the snapshot cameras of the paper's AgI figures.

Bare clone: the snapshot geometry on ideal close-packed crystals (layers come out horizontal
and lettered ABAB / ABCABC) and the repeat unit of a stacking sequence.
"""
import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
SCRIPT = REPO / "experiments" / "es_agi" / "analysis" / "cameras.py"


def _load():
    spec = importlib.util.spec_from_file_location("es_agi_cameras", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load()


def _ideal(kind, labels):
    """An ideal close-packed iodine sublattice (I-I 4.6 A), in a cell like the runs'."""
    a = 4.6
    if kind == "hcp":
        c = a * math.sqrt(8.0 / 3.0)
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 1 / 6, 0.5], [0, 2 / 3, 0.5]])
        cell = np.diag([a, a * math.sqrt(3), c])
        reps = (6, 4, 4)
    else:
        ac = a * math.sqrt(2)
        basis = np.array([[0, 0, 0], [0.5, 0.5, 0], [0.5, 0, 0.5], [0, 0.5, 0.5]])
        cell = np.diag([ac, ac, ac])
        reps = (4, 4, 4)
    frac = np.array([(b + np.array(n)) / np.array(reps) for n in np.ndindex(*reps)
                     for b in basis])
    H = cell * np.array(reps)[:, None]
    pos = frac @ H
    names = np.array([labels] * len(pos))
    return R.Frame(positions=pos, cell=H, names=names, ids=np.arange(len(pos)) + 1)


@pytest.mark.parametrize("kind,label,letters,unit,spacing", [
    ("hcp", "Mg", "BABABABA", "h", 4.6 * math.sqrt(8.0 / 3.0) / 2),
    ("fcc", "Al", None, "c", 4.6 * math.sqrt(2.0 / 3.0)),
])
def test_committed_projection_puts_close_packed_layers_horizontal(kind, label, letters, unit,
                                                                  spacing):
    """An ideal crystal through the product panel: the shown atoms sit on eight
    horizontal rows (heights quantised to 1e-6 A, one close-packed spacing apart), every
    row is lettered, the letters are ABAB for hcp and a 3-cycle for fcc, and the unit is
    h / c."""
    frame = _ideal(kind, label)
    panel = R.product_panel(frame, frame, [label])
    y = panel["xy"][:, 1]
    rows = np.unique(np.round(y, 6))
    assert len(rows) == R.N_LAYERS
    np.testing.assert_allclose(np.diff(rows), spacing, rtol=0, atol=1e-6)
    # each row is one layer: every atom within 1e-6 A of its row's height
    assert np.abs(y - rows[np.argmin(np.abs(y[:, None] - rows[None]), 1)]).max() < 1e-6
    np.testing.assert_allclose(np.sort(panel["layer_y"])[::-1], rows[::-1], atol=1e-6)
    top_down = panel["letters"]
    assert len(top_down) == R.N_LAYERS and set(top_down) <= set("ABC")
    if letters:
        assert top_down == letters
    else:
        assert all(top_down[i] != top_down[i + 1] for i in range(7))
        assert all(top_down[i] != top_down[i + 2] for i in range(6))   # ABC, never ABA
    assert panel["unit"] == unit
    # distinct close-packed layers in the periodic cell: 4 hcp cells along c, and the
    # 4 x 4 x 4 fcc cube's {111} planes close on themselves after 4 (as the gamma run's)
    assert panel["layers_per_period"] == (8 if kind == "hcp" else 4)


@pytest.mark.parametrize("hc,pmax,want", [
    ("hhhhhhhh" * 2, 8, "h"),
    ("cccc" * 2, 4, "c"),
    # s18 at 264 ps, read top down: the research record's unit
    ("chhhccch" * 2, 8, "ccchchhh"),
    # the same stack read bottom up is a different rotation class: direction matters
    ("hccchhhc" * 2, 8, "ccchhhch"),
    ("chc", 3, None),            # shown once only: not confirmed
    ("c?cc", 4, None),
])
def test_committed_the_unit_is_the_lowest_rotation_of_one_period(hc, pmax, want):
    assert R.canon(hc, pmax) == want
