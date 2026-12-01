"""experiments/es_agi/analysis/ag_sites.py, ag_reference.py and the diagnosis page's Ag samples.

Bare (``test_committed_*``): constructed cells whose answer is known (zincblende, rocksalt, one Ag
moved next to another), and the committed reference record's shape. Archive (``test_archive_*``):
the page's samples of halpha_s2 against the research record, and the reference record regenerated.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

from _es import load_analysis

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
SPEC = yaml.safe_load((EXP / "system.yaml").read_text())
REFERENCE = EXP / "expected" / "ag_site_reference.json"

ags = load_analysis("es_agi", "ag_sites")
agr = load_analysis("es_agi", "ag_reference")

#: The research record's reference anti-site levels (same file, ``reference_antisite_used``).
RESEARCH_REFERENCE = {"alpha": 0.8649755271084337, "gamma": 0.13107115963855423,
                      "beta": 0.1674475680499777}


def _fcc(a: float, n: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """(cell, positions) of an fcc lattice of ``n`` cubic cells of side ``a``."""
    base = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    cells = np.array([[i, j, k] for i in range(n) for j in range(n) for k in range(n)])
    return np.eye(3) * a * n, (cells[:, None, :] + base[None]).reshape(-1, 3) * a


def test_committed_zincblende_is_all_tetrahedral_and_no_anti_site():
    cell, iod = _fcc(6.5)
    ag = iod + 6.5 / 4                              # Ag-I = a sqrt(3) / 4 = 2.81 A
    f = ags.site_fractions(cell, ag, iod)
    assert f == {"tetrahedral": 1.0, "octahedral": 0.0, "other": 0.0, "antisite": 0.0}


def test_committed_the_tetrahedral_cut_is_3_2_angstrom():
    """Zincblende stretched to Ag-I 3.25 A: past the 3.2 A cut, so no Ag is tetrahedral."""
    a = 4 * 3.25 / math.sqrt(3)
    cell, iod = _fcc(a)
    assert ags.site_fractions(cell, iod + a / 4, iod)["tetrahedral"] == 0.0
    cell, iod = _fcc(4 * 3.15 / math.sqrt(3))
    assert ags.site_fractions(cell, iod + cell[0, 0] / 12, iod)["tetrahedral"] == 1.0


def test_committed_rocksalt_is_all_octahedral():
    cell, iod = _fcc(6.0)
    ag = iod + np.array([3.0, 0.0, 0.0])            # Ag-I = a / 2 = 3.0 A, six of them
    f = ags.site_fractions(cell, ag, iod)
    assert f["octahedral"] == 1.0 and f["tetrahedral"] == 0.0 and f["antisite"] == 0.0


def test_committed_one_ag_moved_next_to_another_makes_two_anti_sites():
    cell, iod = _fcc(6.5)
    ag = iod + 6.5 / 4
    nn = ag[1:] - ag[0]
    j = 1 + int(np.argmin(np.linalg.norm(nn, axis=1)))      # a nearest Ag, 4.6 A away
    v = ag[j] - ag[0]
    ag[0] = ag[j] - 3.0 * v / np.linalg.norm(v)              # now 3.0 A from it
    assert math.isclose(np.linalg.norm(ag[j] - ag[0]), 3.0)
    assert ags.antisite_fraction(cell, ag) == 2 / len(ag)


def test_committed_reference_record_matches_the_research_levels():
    """The committed levels; equal to the research record's to the last bit (both are the same
    frames through the same arithmetic)."""
    doc = json.loads(REFERENCE.read_text())
    assert doc["_written_by"] == "analysis/ag_reference.py"
    assert set(doc["phases"]) == {"alpha", "beta", "gamma"}
    for p, v in doc["phases"].items():
        assert v["md_run"] == agr.RUNS[p] and v["frames"] == 83
        assert v["antisite_mean"] == RESEARCH_REFERENCE[p]
    assert agr.tail_indices(110001, 200)[0] == 468 * 200 and len(agr.tail_indices(110001, 200)) == 83
