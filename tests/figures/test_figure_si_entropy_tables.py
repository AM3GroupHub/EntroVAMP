"""figures/si/tab_agi_entropy and figures/si/tab_lps_ref: the AgI entropy and Li3PS4 reference tables.

Bare clone (``test_committed_*``): every printed cell is the manuscript's, typed below from
``Supplemental_Material.tex`` at manuscript commit ``bcea8bf``, and each tabular is the
manuscript's row for row; the AgI table's one figdata file is the pinned one.
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path


from test_figure_fig3_lps import TABLE_LPS_REF

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "figures"
sys.path.insert(0, str(FIGURES / "common"))
import paper  # noqa: E402

AGI, LPS_REF = "si/tab_agi_entropy", "si/tab_lps_ref"
ALPHA, BETA, GAMMA = r"AgI ($\alpha$)", r"AgI ($\beta$)", r"AgI ($\gamma$)"
D_BETA, D_GAMMA = r"$\Delta S_{\beta\rightarrow\alpha}$", r"$\Delta S_{\gamma\rightarrow\alpha}$"
EXPT = r"$7.4\pm0.5$"

#: tab:agi_entropy, Supplemental_Material.tex at bcea8bf, lines 1011-1024
#: (EntroVAMP) and 1036-1045 (neighbor count): S_vib, S_config, Total, Expt.
TABLE_AGI = {
    "entrovamp": {
        ALPHA: ("69.482", "4.958", "74.440", "--"),
        BETA: ("67.041", "0.356", "67.397", "--"),
        GAMMA: ("66.542", "0.500", "67.042", "--"),
        D_BETA: ("2.441", "4.602", "7.043", EXPT),
        D_GAMMA: ("2.940", "4.458", "7.398", EXPT),
    },
    "neighbor_count": {
        ALPHA: ("69.482", "3.258", "72.740", "--"),
        BETA: ("67.041", "2.738", "69.779", "--"),
        GAMMA: ("66.542", "1.622", "68.164", "--"),
        D_BETA: ("2.441", "0.520", "2.961", EXPT),
        D_GAMMA: ("2.940", "1.636", "4.576", EXPT),
    },
}
ROW_LABEL = {"gamma": r"$\gamma$", "beta": r"$\beta$", "alpha": r"$\alpha$"}


def _rows(lines: list[str]) -> list[str]:
    """The table rows of a tabular: lines ending in ``\\``, rules and headers excluded."""
    return [ln for ln in lines if ln.endswith(r"\\") and " & " in ln
            and not ln.startswith(("Phase", "Polymorph"))]


def test_committed_table_s9_prints_the_manuscripts_cells():
    assert paper.load(AGI).cells() == TABLE_AGI


def test_committed_table_s9_rows_are_the_manuscripts_in_order():
    rows = _rows(paper.load(AGI).latex_body())
    want = [" & ".join((label, *cells)) + r" \\"
            for block in TABLE_AGI.values() for label, cells in block.items()]
    assert rows == want


def test_committed_table_s9_adds_the_printed_values():
    """Three neighbor-count cells are sums of the printed, not the unrounded, values."""
    e = paper.load(AGI).entropies()
    nc = {p: e[p]["neighbor_count"] for p in e}
    assert f"{e['alpha']['S_vib'] + nc['alpha']:.3f}" == "72.739"
    assert f"{nc['alpha'] - nc['cubic']:.3f}" == "1.635"
    assert f"{e['alpha']['S_vib'] - e['cubic']['S_vib'] + nc['alpha'] - nc['cubic']:.3f}" \
        == "4.575"
    block = TABLE_AGI["neighbor_count"]
    assert (block[ALPHA][2], block[D_GAMMA][1], block[D_GAMMA][2]) == \
        ("72.740", "1.636", "4.576")


#: sha256 of the AgI table's committed record. A legitimate change of the record updates the pin.
AGI_RECORD_SHA256 = "92102319767be9355fda2fe06d208dcb8178aebbda0417a1c3efc57498ea7de9"


def test_committed_table_s9_figdata_is_the_pinned_record():
    """The one file, byte for byte, and its note; the folder holds nothing else."""
    ours = FIGURES / AGI / "figdata"
    assert sorted(p.name for p in ours.iterdir()) == ["provenance.md", "tab_agi_entropy.json"]
    got = hashlib.sha256((ours / "tab_agi_entropy.json").read_bytes()).hexdigest()
    assert got == AGI_RECORD_SHA256


def test_committed_table_s9_record_holds_what_the_table_prints():
    """Per block and row the cells, full precision, in one unit; its source in words; and
    nothing else."""
    rec = paper.load(AGI).load()
    assert set(rec) == {"_artifact", "_source", "units", "rows", "blocks"}
    assert rec["units"] == "J/(K mol of atoms)"
    phases, transitions = ["alpha", "hcp", "cubic"], ["hcp_to_alpha", "cubic_to_alpha"]
    assert rec["rows"] == phases + transitions
    assert list(rec["blocks"]) == ["entrovamp", "neighbor_count"]
    for block in rec["blocks"].values():
        assert list(block) == rec["rows"]
        for p in phases:
            assert set(block[p]) == {"S_vib", "S_config", "total"}
            assert block[p]["total"] == block[p]["S_vib"] + block[p]["S_config"]
            assert block[p]["S_vib"] == rec["blocks"]["entrovamp"][p]["S_vib"]
        for key, lo in zip(transitions, ("hcp", "cubic")):
            row = block[key]
            assert set(row) == {"S_vib", "S_config", "total", "experiment",
                                "experiment_uncertainty"}
            for k in ("S_vib", "S_config"):
                assert row[k] == block["alpha"][k] - block[lo][k], (key, k)
            assert (row["experiment"], row["experiment_uncertainty"]) == (7.4, 0.5)
    assert "experiments/entropy_agi/" in rec["_source"]


def test_committed_tab_lps_ref_prints_the_manuscripts_cells():
    """The literals are tests/figures/test_figure_fig3_lps.py's, which holds the same arrays."""
    cells = paper.load(LPS_REF).cells()
    assert cells == {ROW_LABEL[p]: row for p, row in TABLE_LPS_REF.items()}
    rows = _rows(paper.load(LPS_REF).latex_body())
    assert rows == [f"{ROW_LABEL[p]} & {v} & {c} & ${s} \\pm {e}$ \\\\"
                    for p, (v, c, s, e) in TABLE_LPS_REF.items()]


def test_committed_tab_lps_ref_reads_fig3s_arrays_and_keeps_no_copy():
    tab = paper.load(LPS_REF)
    assert tab.ARRAYS == FIGURES / "fig3_lps" / "figdata" / "fig3_lps.npz"
    assert sorted(p.name for p in (FIGURES / LPS_REF / "figdata").iterdir()) == ["provenance.md"]
