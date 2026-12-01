"""The golden files are the contract every estimator task is measured against.

They were harvested once from the pipeline's own summary_entropy.json files and then
committed; nothing here reads outside the repository.

entropy_runs.json's S_loc / S_loc_m / S_loc_mm are the ARCHIVED pipeline's record at the
m its own selector chose (for some runs a minimum over m: AgI cubic and hcp at m = 6),
not this package's S_loc at the given m and not the paper's table value; its `forced`
flag is an override of the sieve, not of m. They are read only as bounds (S_loc <=
S_atom, here and in test_entropy_core_golden.py) and for the estimator routing check in
test_entropy_assembly.py.
"""
import json
from pathlib import Path

GOLDEN = Path(__file__).parent.parent / "golden"


def _runs():
    return json.loads((GOLDEN / "entropy_runs.json").read_text())


def test_entropy_runs_present_and_typed():
    rows = _runs()
    assert len(rows) >= 400
    for r in rows:
        assert r["units"] == "J/(K mol)"
        assert r["regime"] in {"exchangeable", "non-exchangeable"}
        assert r["K"] is not None and r["N"] is not None


def test_pooled_entropy_never_below_per_atom_mean():
    """Jensen: H(pooled marginal) >= mean of per-atom entropies, in every run."""
    for r in _runs():
        if r["S_pool"] is None or r["S_atom"] is None:
            continue
        assert r["S_pool"] >= r["S_atom"] - 1e-9, r["run"]


def test_s_loc_never_exceeds_s_atom():
    """Conditioning per atom cannot raise the entropy above the unconditioned bound."""
    for r in _runs():
        if r["S_loc"] is None or r["S_atom"] is None:
            continue
        assert r["S_loc"] <= r["S_atom"] + 1e-9, r["run"]


def test_manifest_selected_runs_exist():
    rows = _runs()
    assert sum(r["selected"] for r in rows) >= 100


def test_alpha_agi_matches_published_table():
    """The published AgI alpha S_config is exactly half the run's per-mol S_atom.

    The table is per ATOM of AgI; the run reports per mol of the mobile element, and
    K_I = 1 contributes nothing, so halving is the whole conversion.
    """
    alpha = next(r for r in _runs() if r["run"] == "AgI/alpha_400K_AgK5_lag30")
    table = json.loads((GOLDEN / "paper_table.json").read_text())
    assert abs(alpha["S_atom"] / 2.0 - table["AgI_400K"]["alpha"]["S_config"]) < 5e-4
