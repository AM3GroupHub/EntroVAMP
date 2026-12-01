"""experiments/es_agi/analysis, on synthetic inputs and the CSV (bare clone).

The census is three small rules -- classify, first conversion, the product windows --
applied to a-CNA fractions of the iodine sublattice. Each rule is checked here on a case
whose answer is known by construction, and `classify` on the campaign's own table; the
real arms are re-measured in tests/es/test_experiment_es_agi.py.
"""
import csv
from pathlib import Path

import numpy as np
import pytest

from _es import EXPERIMENTS, load_analysis

census = load_analysis("es_agi", "census")
acna = load_analysis("es_agi", "acna")
CSV = Path(__file__).parent.parent / "fixtures" / "agi_es380_products.csv"
ROWS = list(csv.DictReader(CSV.open()))


def test_the_fixture_is_the_campaigns_32_rows_in_the_csvs_columns():
    assert len(ROWS) == 32
    assert tuple(ROWS[0]) == census.CSV_COLUMNS


def test_classify_reproduces_the_csvs_product_column_on_all_32_rows():
    """On the CSV's own (rounded) window means, first conversion AND 1 ns. The 1 ns
    rows carry no bcc column, so the ones that are not alpha are checked with bcc 0,
    and the one alpha row (path_hcp_s8) by its missing close-packed signal."""
    for r in ROWS:
        if r["conv_ps"] == "":
            assert r["c_product"] == census.UNCONVERTED, r["arm"]
        else:
            got = census.classify(float(r["c_fcc"]), float(r["c_hcp"]), float(r["c_bcc"]))
            assert got == r["c_product"], r["arm"]
        if r["e_product"] != "alpha":
            assert census.classify(float(r["e_fcc"]), float(r["e_hcp"]), 0.0) == \
                r["e_product"], r["arm"]
        else:
            assert float(r["e_fcc"]) + float(r["e_hcp"]) < 0.6


@pytest.mark.parametrize("fcc, hcp, bcc, want", [
    (0.0, 0.0, 0.9, "alpha"), (0.7, 0.1, 0.0, "gamma"), (0.1, 0.7, 0.0, "beta"),
    (0.45, 0.45, 0.0, "sd"), (0.3, 0.2, 0.1, "mixed"),
    (0.61, 0.19, 0.51, "alpha"),                      # bcc is read first
    (0.61, 0.2, 0.0, "sd"),                           # 'hcp < 0.2' is strict
])
def test_classify_is_first_match_in_the_harvests_order(fcc, hcp, bcc, want):
    assert census.classify(fcc, hcp, bcc) == want


T = np.arange(0.0, 200.0, 5.0)


def test_a_dip_shorter_than_the_sustain_window_is_not_a_conversion():
    bcc = np.where((T >= 50) & (T < 65), 0.05, 0.8)          # 15 ps below, then back
    assert census.first_conversion(T, bcc, sustain_ps=20.0) is None


def test_a_sustained_loss_converts_at_its_first_sample():
    bcc = np.where(T >= 50, 0.05, 0.8)
    assert census.first_conversion(T, bcc, sustain_ps=20.0) == 50.0


def test_the_end_of_a_run_cannot_convert_on_too_few_samples():
    bcc = np.where(T >= 190, 0.05, 0.8)                        # last two samples only
    assert census.first_conversion(T, bcc, sustain_ps=20.0) is None


ES = {"classify": {"alpha_bcc": 0.5, "pure": 0.6, "other_below": 0.2, "sd_sum": 0.6},
      "agag_ordered_cut": 3.5, "window_ps": 50.0, "sustain_ps": 20.0, "bcc_lost": 0.2,
      "min_sustain_samples": 3, "kT_eV": 0.03275}


def test_unconverted_arm_has_no_conversion(tmp_path):
    rows = np.column_stack([T, np.full_like(T, 0.8), np.zeros_like(T), np.zeros_like(T),
                            np.full_like(T, 3.0)])
    rec = census.arm_record("x_s1", "chord", rows, ES, tmp_path / "COLVAR")  # never read
    assert rec["conv_ps"] is None and rec["bias_kT"] is None
    assert rec["c_product"] == census.UNCONVERTED == "none"
    assert rec["e_product"] == "alpha" and rec["e_ag"] == "disordered"
    tally = census.census([rec], ["chord"])
    assert tally["at_conversion"] == {"none": 1} and tally["converted"] == 0
    assert tally["at_conversion_summary_split"]["unconverted"] == 1


def _record(arm, chord, conv, product, c_hcp=0.4):
    return {"arm": arm, "chord": chord, "conv_ps": conv, "bias_kT": None if conv is None
            else 50.0, "c_ag": None if conv is None else "ordered", "c_hcp": None
            if conv is None else c_hcp, "c_product": product, "e_product": product}


def test_the_acna_tally_is_labelled_and_counts_every_arm():
    """census_acna counts every arm, under the config's label."""
    later = [f"h_s{n}" for n in range(9, 21)]
    arms = {"h": [f"h_s{n}" for n in range(1, 21)], "p": [f"p_s{n}" for n in range(1, 25)]}
    recs = [_record(a, ch, 100.0, "beta" if a in later else "sd")
            for ch, lst in arms.items() for a in lst]
    t = census.tallies(recs, {"census_acna_label": "A"}, {"es": {"arms": arms}})
    assert list(t) == ["census_acna"] and t["census_acna"]["label"] == "A"
    assert t["census_acna"]["by_chord"] == {"h": 20, "p": 24}
    assert t["census_acna"]["at_conversion"] == {"sd": 32, "beta": 12}


def _md_tree(tmp_path, runs: dict, link: bool = True):
    """md/<sys>/results/manifest.yaml with ``runs`` {name: n_dumps}; each run's files
    and colvar / deck companions created (unless ``link`` is False)."""
    import yaml
    res = tmp_path / "md" / "sys" / "results"
    res.mkdir(parents=True)
    entries = []
    for name, n in runs.items():
        files = [f"tree/{name}/traj{i}.lammpstrj" for i in range(n)]
        comp = {"colvar": f"tree/{name}/COLVAR", "deck": f"tree/{name}/plumed.dat"}
        entries.append({"name": name, "files": files, "n_atoms": 4, "type_map": {1: "Ag"},
                        "timestep_fs": 100, "temperature_K": 380, "has_velocities": True,
                        "companions": comp})
        if link:
            for f in files + list(comp.values()):
                (res / f).parent.mkdir(parents=True, exist_ok=True)
                (res / f).write_text("x\n")
    (res / "manifest.yaml").write_text(yaml.safe_dump({"contract": 2, "system": "sys",
                                                       "runs": entries}))
    return tmp_path / "md"


def test_each_arm_is_read_through_its_md_run(tmp_path):
    """arm -> md/ run <md_system>/<md_run_prefix><arm>: its ONE dump and its colvar
    companion, in system.yaml's order; no data root anywhere."""
    md = _md_tree(tmp_path, {"gnn_h_s1": 1, "gnn_p_s1": 1, "gnn_h_s2": 1})
    cfg = {"md_system": "sys", "md_run_prefix": "gnn_"}
    spec = {"es": {"arms": {"h": ["h_s1", "h_s2"], "p": ["p_s1"]}}}
    assert census.md_run_name(cfg, "h_s9") == "sys/gnn_h_s9"
    got = census.arm_runs(cfg, spec, md_root=md)
    res = md / "sys" / "results" / "tree"
    assert got == [("h_s1", "h", res / "gnn_h_s1" / "traj0.lammpstrj", res / "gnn_h_s1" / "COLVAR"),
                   ("h_s2", "h", res / "gnn_h_s2" / "traj0.lammpstrj", res / "gnn_h_s2" / "COLVAR"),
                   ("p_s1", "p", res / "gnn_p_s1" / "traj0.lammpstrj", res / "gnn_p_s1" / "COLVAR")]


def test_an_unlinked_or_split_arm_is_refused_by_name(tmp_path):
    from entrovamp.data.md_runs import MdRunError, MdRunMissingLink
    cfg = {"md_system": "sys", "md_run_prefix": "gnn_"}
    md = _md_tree(tmp_path / "a", {"gnn_h_s1": 1}, link=False)
    with pytest.raises(MdRunMissingLink, match="gnn_h_s1.*link_results"):
        census.arm_runs(cfg, {"es": {"arms": {"h": ["h_s1"]}}}, md_root=md)
    md = _md_tree(tmp_path / "b", {"gnn_h_s1": 2})
    with pytest.raises(SystemExit, match="ONE dump per arm, the manifest lists 2"):
        census.arm_runs(cfg, {"es": {"arms": {"h": ["h_s1"]}}}, md_root=md)
    md = _md_tree(tmp_path / "c", {"gnn_h_s1": 1})
    with pytest.raises(MdRunError, match="no run 'gnn_h_s2'"):
        census.arm_runs(cfg, {"es": {"arms": {"h": ["h_s1", "h_s2"]}}}, md_root=md)


def test_a_converted_arm_reads_the_product_and_the_bias_before_it(tmp_path):
    bcc = np.where(T >= 100, 0.0, 0.8)
    fcc = np.where(T >= 100, 0.8, 0.0)
    rows = np.column_stack([T, bcc, fcc, np.zeros_like(T), np.where(T >= 100, 4.6, 3.0)])
    colvar = tmp_path / "COLVAR"
    t = np.arange(0.0, 200.0, 0.1)
    bias = np.minimum(t, 150.0) * 0.03275 / 10.0          # 10 kT at t = 100
    colvar.write_text("#! FIELDS time s_alpha metad.bias\n" + "".join(
        f" {a:.6f} 0.1 {b:.16f}\n" for a, b in zip(t, bias)))
    rec = census.arm_record("x_s1", "chord", rows, ES, colvar)
    assert rec["conv_ps"] == 100.0 and rec["c_product"] == "gamma"
    assert rec["c_ag"] == "ordered" and rec["c_peak"] == 4.6
    assert rec["bias_kT"] == 10.0


# ------------------------------------------------------------------------- a-CNA
def _lattice(basis, reps, cell):
    pts = [np.asarray(b) + np.array([i, j, k]) for i in range(reps[0])
           for j in range(reps[1]) for k in range(reps[2]) for b in basis]
    frac = np.asarray(pts) / np.asarray(reps)
    return frac @ cell, cell


def _fcc(a=4.0, n=4):
    cell = np.diag([n * a] * 3).astype(float)
    return _lattice([(0, 0, 0), (.5, .5, 0), (.5, 0, .5), (0, .5, .5)], (n,) * 3, cell)


def _bcc(a=4.0, n=4):
    cell = np.diag([n * a] * 3).astype(float)
    return _lattice([(0, 0, 0), (.5, .5, .5)], (n,) * 3, cell)


def _hcp(a=4.0, n=(4, 4, 3)):
    c = a * np.sqrt(8.0 / 3.0)
    # orthohexagonal setting: a x a sqrt3 x c, 4 atoms per cell, a restricted-triclinic
    # (here orthogonal) LAMMPS cell as the dumps have
    cell = np.diag([n[0] * a, n[1] * a * np.sqrt(3.0), n[2] * c])
    basis = [(0, 0, 0), (.5, .5, 0), (.5, 1 / 6, .5), (0, 2 / 3, .5)]
    return _lattice(basis, n, cell)


@pytest.mark.parametrize("make, label", [(_fcc, "fcc"), (_bcc, "bcc"), (_hcp, "hcp")])
def test_acna_labels_an_ideal_lattice_as_itself(make, label):
    pytest.importorskip("freud")
    pos, cell = make()
    rng = np.random.default_rng(0)
    pos = pos + rng.normal(scale=0.02, size=pos.shape)       # thermal-ish, and off-lattice
    got = acna.acna_fractions(cell, pos)
    assert got[label] == 1.0, got
    assert sum(got.values()) == pytest.approx(1.0)


def test_acna_reads_unwrapped_coordinates_many_images_out():
    """Ag in alpha diffuses ~190 A in a 29 A box: the fractional wrap must survive it."""
    pytest.importorskip("freud")
    pos, cell = _bcc()
    shifted = pos + np.array([7, -5, 3]) @ cell
    assert acna.acna_fractions(cell, shifted) == acna.acna_fractions(cell, pos)


def test_a_sheared_cell_is_read_back_as_the_dumps_tuple():
    cell = np.array([[10.0, 0, 0], [1.5, 9.0, 0], [0.5, -0.25, 8.0]])
    assert acna.cell_tuple(cell)[:6] == (10.0, 9.0, 8.0, 1.5, 0.5, -0.25)
    with pytest.raises(ValueError, match="restricted"):
        acna.cell_tuple(cell.T)


def test_the_agag_peak_is_the_nearest_neighbour_shell():
    """Within a bin (0.05 A) of a/sqrt(2) on a thermally broadened fcc lattice. (On the
    IDEAL lattice the 3-bin smoothing turns the delta into a 3-bin plateau and argmax
    takes its first bin, 2.775: the source's arithmetic, kept.)"""
    pos, cell = _fcc(a=4.0, n=5)
    pos = pos + np.random.default_rng(1).normal(scale=0.08, size=pos.shape)
    assert acna.peak(cell, pos) == pytest.approx(4.0 / np.sqrt(2.0), abs=0.05)



def test_the_two_readers_live_in_the_package_not_in_the_experiment():
    """They were copies in the analysis/ tree until they were lifted into
    entrovamp.es. A copy reappearing beside census.py would be imported by nothing
    and drift unseen; the driver must use the package's."""
    for exp in ("es_agi",):
        for name in ("colvar.py", "lammps_frames.py"):
            assert not (EXPERIMENTS / exp / "analysis" / name).exists(), f"{exp}/{name}"
    for exp, driver in (("es_agi", "census.py"),):
        src = (EXPERIMENTS / exp / "analysis" / driver).read_text()
        assert "from entrovamp.es import colvar, lammps_frames" in src, driver
