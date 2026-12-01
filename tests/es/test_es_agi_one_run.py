"""experiments/es_agi/analysis/one_run.py: the paper's product rule on ONE run folder.

Archive (``test_archive_*``, registered in tests/conftest.py by prefix): on the folders
of archived runs read through md/es/agi, the one-run entry gives exactly the census's
row of expected/agi_es380.json for that run -- every field of ``arms``, the ``stacking``
entry, the ``products`` class -- for one run of each product class of the record
(sd, beta, gamma, none) and h_alpha runs among them.

Bare clone (``test_committed_*`` and the synthetic cases): small dumps built from ideal
lattices (fcc and bcc iodine, analysis/stacking.py's own builder): the torn last frame,
a COLVAR line being written, the run that never converts, the incomplete product
window, a missing COLVAR, and two runs on one folder giving the same bytes.

The diagnosis page (``--plot``): on the synthetic runs, each panel's "not drawn" statement,
the panels a full run folder feeds, the header's verdict as the record's words, and no file
written but the page; on archived runs, the page's series give the census row back.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from _es import load_analysis

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
EXPECTED = json.loads((EXP / "expected" / "agi_es380.json").read_text())
SPEC = yaml.safe_load((EXP / "system.yaml").read_text())

one = load_analysis("es_agi", "one_run")
st = load_analysis("es_agi", "stacking")

#: One archived run of each product class of the record, h_alpha ones first; the
#: classes are asserted against expected/agi_es380.json below.
ARCHIVED = {"halpha_s1": "sd", "halpha_s2": "gamma", "halpha_s20": "beta",
            "path_hcp_s8": "none"}


# --------------------------------------------------------------- synthetic runs
def _frame(step: int, cell, types, pos) -> str:
    lx, ly, lz = cell[:3]
    head = (f"ITEM: TIMESTEP\n{step}\nITEM: NUMBER OF ATOMS\n{len(types)}\n"
            f"ITEM: BOX BOUNDS pp pp pp\n0 {lx}\n0 {ly}\n0 {lz}\nITEM: ATOMS id type x y z\n")
    return head + "".join(f"{i + 1} {t} {x:.6f} {y:.6f} {z:.6f}\n"
                          for i, (t, (x, y, z)) in enumerate(zip(types, pos)))


def _lattice(kind: str):
    """(cell, types, positions): iodine (type 2) on an ideal fcc or bcc lattice, silver
    (type 1) on a shifted copy of it."""
    if kind == "fcc":
        cell, iod = st._fcc(7.0)
        shift = np.array([3.5, 0.0, 0.0])
    else:
        a, n = 5.1, 4                             # 4 x 4 x 8 cells: 256 I, as fcc
        base = np.array([[0, 0, 0], [.5, .5, .5]])
        cells = np.array([[i, j, k] for i in range(n) for j in range(n)
                          for k in range(2 * n)])
        iod = ((cells[:, None, :] + base[None]).reshape(-1, 3)) * a
        cell = (a * n, a * n, 2 * a * n, 0.0, 0.0, 0.0)
        shift = np.array([a / 2, a / 4, 0.0])
    ag = (iod + shift) % np.array(cell[:3])
    types = [1] * len(ag) + [2] * len(iod)
    return cell, types, np.vstack([ag, iod])


def _run(tmp: Path, kind: str, n_frames: int, *, torn=False, colvar=True,
         colvar_torn=False, name="es380_agi_halpha_s99", n_bcc=0,
         colvar_text=None) -> Path:
    """A run folder: ``n_frames`` frames 5 ps apart (5000 steps of 1 fs), the first
    ``n_bcc`` of them bcc iodine and the rest ``kind``; the COLVAR every 1 ps with a
    bias rising 0.1 eV per ps (or ``colvar_text`` as written)."""
    d = tmp / name
    d.mkdir()
    cell, types, pos = _lattice(kind)
    frames = [_frame(5000 * i, *(_lattice("bcc") if i < n_bcc else (cell, types, pos)))
              for i in range(n_frames)]
    text = "".join(frames)
    if torn:                                      # the next frame, half written
        nxt = _frame(5000 * n_frames, cell, types, pos).splitlines(keepends=True)
        text += "".join(nxt[: 9 + len(types) // 2]) + "7 2 1.0"
    (d / "traj.lammpstrj").write_text(text)
    if colvar_text is not None:
        (d / "COLVAR").write_text(colvar_text)
    elif colvar:
        rows = "".join(f"{t:.1f} 0.5 {0.1 * t:.6f}\n" for t in range(5 * n_frames))
        (d / "COLVAR").write_text("#! FIELDS time s metad.bias\n" + rows
                                  + ("999.0 0.5" if colvar_torn else ""))
    return d


@pytest.fixture(scope="module")
def complete_fcc(tmp_path_factory):
    """Three bcc frames (0, 5, 10 ps), then fcc: converts at 15 ps; ends at 70 ps,
    exactly 1 ps past the window's end (15 + 50 + 1 = 66 <= 70)."""
    d = _run(tmp_path_factory.mktemp("fcc"), "fcc", 15, n_bcc=3)
    return d, one.analyse(d)


def test_a_converted_run_with_its_window_gets_the_rule_s_class(complete_fcc):
    _d, r = complete_fcc
    assert r["first_conversion_ps"] == 15.0 and r["length_analysed_ps"] == 70.0
    assert r["row"]["n_samples"] == 15 and r["row"]["c_product"] == "gamma"
    assert r["window_complete"] and r["stacking"]["unit"] == "c"
    assert r["stacking_window"]["times_ps"] == st.window_times(15.0, 70.0,
                                                               SPEC["es"]["stacking"])
    assert r["product"] == r["product_class"] == "gamma"
    # the bias at conversion as the census reports it: max metad.bias over the COLVAR
    # rows up to t_conv (0.1 eV/ps x 15 ps) / kT, 1 decimal -- not zero
    assert r["bias_kT_at_conversion"] == round(1.5 / SPEC["es"]["kT_eV"], 1) == 45.8
    assert r["dump"]["torn_last_frame"] is False and r["statements"] == []


@pytest.mark.parametrize("n_frames, product", [
    (14, "undetermined (window incomplete)"),     # ends 50 ps after conversion: 65 > 64
    (15, "gamma")])                               # ends 55 ps after: 65 <= 69
def test_the_window_needs_50_ps_and_the_1_ps_margin_after_conversion(tmp_path, n_frames,
                                                                    product):
    r = one.analyse(_run(tmp_path, "fcc", n_frames, n_bcc=3))
    assert r["first_conversion_ps"] == 15.0
    assert r["length_analysed_ps"] == 5.0 * (n_frames - 1)
    assert r["product"] == product
    assert r["window_complete"] is (product == "gamma")


def test_two_runs_on_one_folder_give_the_same_bytes(complete_fcc, tmp_path):
    d, r = complete_fcc
    for k in ("a", "b"):
        assert one.main([str(d), "--out", str(tmp_path / f"{k}.json")]) == 0
    a, b = (tmp_path / "a.json").read_bytes(), (tmp_path / "b.json").read_bytes()
    assert a == b and json.loads(a) == json.loads(json.dumps(r))
    assert str(tmp_path) not in a.decode() and str(d.parent) not in a.decode()


def test_the_step_wrapper_runs_the_entry_from_the_caller_s_folder(complete_fcc, tmp_path):
    """run/10_analyze_run.sh DIR --out JSON, DIR and JSON relative to the caller."""
    import os
    import shutil
    import subprocess
    import sys
    bash = shutil.which("bash") or "bash"     # the step is a bash script: no skip
    d, r = complete_fcc
    env = {**os.environ, "ENTROVAMP_PY": sys.executable,
           "PYTHONPATH": os.pathsep.join([str(REPO / "src"),
                                          os.environ.get("PYTHONPATH", "")])}
    res = subprocess.run([bash, str(EXP / "run" / "10_analyze_run.sh"),
                          os.path.relpath(d, tmp_path), "--out", "w.json"],
                         cwd=tmp_path, env=env, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr
    assert "product: gamma" in res.stdout
    assert json.loads((tmp_path / "w.json").read_text()) == json.loads(json.dumps(r))
    bad = subprocess.run([bash, str(EXP / "run" / "10_analyze_run.sh")], env=env,
                         capture_output=True, text=True)
    assert bad.returncode == 2 and "usage" in bad.stderr
    gone = subprocess.run([bash, str(EXP / "run" / "10_analyze_run.sh"), "no_such_dir"],
                          cwd=tmp_path, env=env, capture_output=True, text=True)
    assert gone.returncode == 2 and "10_analyze_run: no_such_dir is not a folder" in gone.stderr


def test_a_torn_last_frame_is_read_up_to_the_last_whole_frame(tmp_path):
    r = one.analyse(_run(tmp_path, "fcc", 12, torn=True, colvar_torn=True))
    assert r["dump"]["whole_frames"] == 12 and r["dump"]["torn_last_frame"]
    assert r["dump"]["last_whole_step"] == 55000 and r["dump"]["tail_bytes"] > 0
    assert r["length_analysed_ps"] == 55.0 and r["product"] == "gamma"
    assert any("last frame is torn" in s and "step 55000" in s for s in r["statements"])
    assert r["colvar_incomplete_last_line_bytes"] == len("999.0 0.5")
    assert any("COLVAR's last line is incomplete" in s for s in r["statements"])
    assert "last frame torn" in "\n".join(one.lines(r))


def test_a_run_that_never_converts_is_none_within_its_length(tmp_path):
    r = one.analyse(_run(tmp_path, "bcc", 22))
    assert r["first_conversion_ps"] is None and r["bias_kT_at_conversion"] is None
    assert r["product"] == "none within 105 ps" and r["product_class"] == "none"
    assert r["stacking"] is not None                       # the census's last 100 ps
    assert any("never converts within the 105 ps" in s for s in r["statements"])
    short = one.analyse(_run(tmp_path, "bcc", 5, name="es380_agi_halpha_s98"))
    assert short["product"] == "none within 20 ps" and short["stacking"] is None
    assert any("no stacking is read" in s for s in short["statements"])


def test_a_run_ending_inside_the_window_is_undetermined(tmp_path):
    r = one.analyse(_run(tmp_path, "fcc", 8))
    assert r["first_conversion_ps"] == 0.0 and r["length_analysed_ps"] == 35.0
    assert not r["window_complete"] and r["product_class"] is None
    assert r["product"] == "undetermined (window incomplete)"
    assert r["stacking_window"]["times_ps"] == [5.0, 16.25, 27.5, 38.75, 50.0]
    assert r["stacking_window"]["frames_read_ps"] == [5.0, 15.0, 30.0]
    assert any("ends 35 ps after its first conversion" in s and "decides nothing" in s
               for s in r["statements"])


@pytest.mark.parametrize("text, words", [
    ("#! FIELDS time s_alpha opes.bias\n0.0 0.1 0.0\n5.0 0.1 0.1\n",
     "has no metad.bias (its fields: time s_alpha opes.bias)"),
    ("#! FIELDS time s_alpha metad.bias\n",
     "cannot be read (COLVAR: a '#! FIELDS' header and no rows)")],
    ids=["no-metad-bias", "header-only"])
def test_a_colvar_the_census_cannot_read_is_refused_in_one_line(tmp_path, text, words):
    d = _run(tmp_path, "fcc", 15, n_bcc=3, colvar_text=text)
    with pytest.raises(SystemExit) as e:
        one.analyse(d)
    msg = str(e.value)
    assert words in msg and "--colvar" in msg and "metad.bias" in msg
    assert "\n" not in msg and str(tmp_path) not in msg


def test_a_bad_colvar_is_refused_before_the_dump_is_read(tmp_path, monkeypatch):
    """The COLVAR check comes first: with a dump of ONE frame (which dump_state would
    refuse) the refusal is the COLVAR's, and neither the dump index nor the a-CNA pass
    is reached."""
    d = _run(tmp_path, "fcc", 1, colvar_text="#! FIELDS time s_alpha\n0.0 0.1\n")

    def never(*a, **k):
        raise AssertionError("the dump was read before the COLVAR was checked")
    monkeypatch.setattr(one, "dump_state", never)
    monkeypatch.setattr(one._census(), "arm_series", never)
    with pytest.raises(SystemExit, match="has no metad.bias"):
        one.analyse(d)


def test_a_missing_colvar_is_refused_naming_the_file(tmp_path):
    d = _run(tmp_path, "fcc", 12, colvar=False)
    with pytest.raises(SystemExit, match="no COLVAR COLVAR in es380_agi_halpha_s99/"):
        one.analyse(d)
    with pytest.raises(SystemExit, match="no dump"):
        one.analyse(d, dump=d / "absent.lammpstrj")


def test_the_run_name_and_cv_come_from_the_folder_without_a_launch_json(complete_fcc):
    _d, r = complete_fcc
    assert r["run"] == "halpha_s99" and r["chord"] is None
    assert r["files"] == {"dump": "traj.lammpstrj", "colvar": "COLVAR",
                          "names_from": "run/07_md.sh's names (traj.lammpstrj, COLVAR); "
                                        "no launch.json"}


# ----------------------------------------------------------------- archived runs
def _md_folder(arm: str):
    from entrovamp.data.md_runs import (MdRunError, MdRunMissingLink, find_md_root,
                                        read_md_run)
    try:
        run = read_md_run(f"es/agi/gnn_{arm}", md_root=find_md_root(EXP))
        dump = run.paths()[0]
        run.companion("colvar")
    except (MdRunError, MdRunMissingLink):
        return None
    return Path(dump).parent if Path(dump).is_file() else None


def test_committed_the_archived_choice_covers_every_class_and_h_alpha():
    assert {a: EXPECTED["products"][a] for a in ARCHIVED} == ARCHIVED
    assert set(ARCHIVED.values()) == set(EXPECTED["products"].values())
    assert any(EXPECTED["arms"][a]["chord"] == "h_alpha" for a in ARCHIVED)


# ------------------------------------------------------------ the diagnosis page
page = load_analysis("es_agi", "diagnosis_page")

DECK = ("metad: METAD ARG=s_alpha PACE=25 HEIGHT=0.0327 SIGMA=0.008 BIASFACTOR=100 TEMP=380 "
        "FILE=HILLS\nPRINT ARG=s_alpha,s_hcp,metad.bias FILE=COLVAR STRIDE=100\n")


def _full_run(tmp: Path, name="es380_agi_halpha_s1") -> Path:
    """The fcc run of :func:`_run` (converting at 15 ps) with what the page reads besides the
    dump: a COLVAR of s_alpha and s_hcp, the h_alpha deck and an lmp.log of two thermo
    sections, the second ending in a torn row."""
    rows = "".join(f"{t:.1f} {0.15 + 0.05 * t:.6f} {7.2 - 0.05 * t:.6f} {0.1 * t:.6f}\n"
                   for t in range(75))
    d = _run(tmp, "fcc", 15, n_bcc=3, name=name,
             colvar_text="#! FIELDS time s_alpha s_hcp metad.bias\n" + rows)
    (d / "plumed_agi_mh1_halpha_380.dat").write_text(DECK)
    head = "   Step          Temp          PotEng         Volume\n"
    equil = "".join(f"{s} 380.0 -11850.0 17900.0\n" for s in range(0, 10001, 250))
    prod = "".join(f"{s} 380.0 {-11850.0 - s * 1e-4:.4f} 17900.0\n" for s in range(0, 70001, 500))
    (d / "lmp.log").write_text(head + equil + "Loop time of 1.0 on 1 procs\n" + head + prod
                               + "70500 380.0 -118")
    return d


def _texts(fig, gid):
    return [t for t in fig.findobj(lambda a: hasattr(a, "get_text")) if t.get_gid() == gid]


def _page(d: Path, tmp: Path, **kw):
    import tempfile
    r, ctx = one._analyse(d)
    dg = one._census()._sibling("diagnosis")
    with tempfile.TemporaryDirectory() as t:
        cr, _ = one._colvar_whole_lines(ctx["colvar"], Path(t))
        data = dg.collect(d, r, ctx["rows"], ctx["dump"], cr, ctx["spec"], ctx["types"],
                          checkpoint=tmp / "absent.ckpt", log=lambda m: None, **kw)
    data["campaign"] = None
    return r, data


def _gid(fig, gid):
    return [a for a in fig.findobj() if getattr(a, "get_gid", lambda: None)() == gid]


def _all_text(fig):
    return " ".join(" ".join(t.get_text() for t in fig.findobj(
        lambda a: hasattr(a, "get_text"))).split())


PATH_DECK = (
    "s_path: COMBINE ARG=s_alpha,s_hcp COEFFICIENTS=0.160985,-0.072864 "
    "PARAMETERS=0.150212,7.184423 POWERS=1,1 PERIODIC=NO\n"
    "s_perp: COMBINE ARG=s_alpha,s_hcp COEFFICIENTS=0.145729,0.080492 "
    "PARAMETERS=0.150212,7.184423 POWERS=1,1 PERIODIC=NO\n"
    "uwall: UPPER_WALLS ARG=s_perp AT=+0.08 KAPPA=510.0\nlwall: LOWER_WALLS ARG=s_perp AT=-0.08 "
    "KAPPA=510.0\nmetad: METAD ARG=s_path PACE=25 HEIGHT=0.0327 SIGMA=0.0022 FILE=HILLS\n")


def test_page_bare_run_says_what_each_panel_lacks(complete_fcc, tmp_path):
    """No deck, no lmp.log, no s_alpha / s_hcp, no checkpoint, a run of no campaign CV: each
    panel says so; the COLVAR, 4 ps longer than the dump, is cut at the dump's end, with a note."""
    d, _r = complete_fcc
    r, data = _page(d, tmp_path)
    assert set(data["missing"]) == {"cv", "energy", "plane", "classifier", "comparison"}
    assert data["biased"] is None and "no PLUMED deck" in data["missing"]["cv"]
    assert "biased CV is unknown" in data["missing"]["energy"]
    assert "s_alpha and s_hcp" in data["missing"]["plane"]
    assert "absent.ckpt" in data["missing"]["classifier"]
    assert data["colvar"]["time"][-1] == 70.0
    assert any("the COLVAR runs to 74 ps, past the dump's last whole frame at 70 ps" in n
               for n in data["page_notes"])
    fig = page.figure(data)
    shown = " ".join(" ".join(t.get_text() for t in _texts(fig, "not_drawn")).split())
    for why in data["missing"].values():
        assert " ".join(why.split()[:4]) in shown
    assert [t.get_text() for t in _texts(fig, "verdict")] == [
        "first conversion at 15 ps   |   stacking unit c (3C) in 5/5 window frames   |   "
        "product: gamma"]
    assert "biased CV unknown (no deck)" in _all_text(fig)


def test_page_full_run_draws_every_panel_it_has_data_for(tmp_path):
    d = _full_run(tmp_path)
    r, data = _page(d, tmp_path, comparison=one.comparison(
        one.analyse(d), EXP / "expected" / "agi_es380.json", "h_alpha"))
    data["campaign"] = {a: (row["conv_ps"], EXPECTED["products"][a])
                        for a, row in EXPECTED["arms"].items() if row["chord"] == "h_alpha"}
    assert r["product"] == "gamma" and data["biased"] == "s_alpha"
    assert set(data["missing"]) == {"classifier"}
    # the page draws the census's own rows, every one, and its Ag samples are at their times
    rows = one._census().arm_series(d / "traj.lammpstrj", SPEC["es"], 2, 1)
    assert np.array_equal(data["rows"], rows) and np.array_equal(data["ag"]["t_ps"], rows[:, 0])
    e = data["energy"]
    # the production section only, its torn last row skipped, each row beside the COLVAR
    # row of its time
    assert e["n"] == 141 and e["last_ps"] == 70.0
    assert np.allclose(e["e_atom"], (-11850.0 - e["t_ps"] * 1e3 * 1e-4) / 512)
    on_grid = np.isclose(e["t_ps"], np.round(e["t_ps"]))
    assert np.allclose(e["s"][on_grid], 0.15 + 0.05 * e["t_ps"][on_grid], atol=1e-6)
    kinds = [s["kind"] for s in data["snapshots"]]
    assert kinds[:2] == ["start", "conversion"] and kinds.count("window") == 5
    assert [s["t_ps"] for s in data["snapshots"] if s["kind"] == "window"] == \
        r["stacking_window"]["frames_read_ps"]
    assert all(s["unit"] == "c" for s in data["snapshots"] if s["kind"] == "window")
    fig = page.figure(data)
    assert [t.get_text() for t in _texts(fig, "verdict")] == [
        "first conversion at 15 ps   |   stacking unit c (3C) in 5/5 window frames   |   "
        "product: gamma"]
    assert len(_texts(fig, "not_drawn")) == 1
    # the bias at conversion: a dotted segment at the record's value over [0, conversion]
    (seg,) = _gid(fig, "bias_at_conversion")
    assert list(seg.get_xdata()) == [0, 15.0] and list(seg.get_ydata()) == [45.8, 45.8]
    # the anti-site levels are exactly the committed reference record's
    ref = json.loads((EXP / "expected" / "ag_site_reference.json").read_text())["phases"]
    for p, v in ref.items():
        (line,) = _gid(fig, f"ag_ref_{p}")
        assert list(line.get_ydata()) == [100 * v["antisite_mean"]] * 2
    # the paper's run of this name (halpha_s1) is an open ring, and said to be one of the 20
    assert len(_gid(fig, "same_name")) == 1
    assert ("the paper's run named halpha_s1 (first conversion 670 ps; open ring) is one of "
            "the 20") in _all_text(fig)
    # a same-named paper run that never converts has no dot, and the line says so
    data["campaign"] = {**data["campaign"], "halpha_s1": (None, "none")}
    fig = page.figure(data)
    assert _gid(fig, "same_name") == []
    assert ("the paper's run named halpha_s1 (never converts, not plotted) is one of the 20"
            in _all_text(fig))


def test_page_path_deck_draws_only_the_path_s_end_phases(tmp_path):
    rows = "".join(f"{t:.1f} 0.15 7.18 0.0 0.0 {0.1 * t:.6f}\n" for t in range(70))
    d = _run(tmp_path, "fcc", 15, n_bcc=3, name="es380_agi_path_hcp_s1",
             colvar_text="#! FIELDS time s_alpha s_hcp s_path s_perp metad.bias\n" + rows)
    (d / "plumed_agi_mh1_path_hcp_380.dat").write_text(PATH_DECK)
    _r, data = _page(d, tmp_path)
    assert data["biased"] == "s_path" and data["off_path"] == ["gamma"]
    assert data["anchor_cv"]["gamma"] is None
    assert abs(data["anchor_cv"]["alpha"]) < 1e-5 and 1.0 < data["anchor_cv"]["beta"] < 1.05
    text = _all_text(page.figure(data))
    assert "Gamma lies off this path" in text and "s_path [nats]" not in text


@pytest.mark.parametrize("record, line", [
    ({"first_conversion_ps": None, "stacking": None, "product": "none within 105 ps"},
     "no conversion: none within 105 ps"),
    ({"first_conversion_ps": 0.0, "window_complete": False, "stacking": None,
      "product": "undetermined (window incomplete)"},
     "first conversion at 0 ps   |   product: undetermined (window incomplete)"),
    ({"first_conversion_ps": 90.0, "window_complete": True, "stacking_mode_tied": False,
      "stacking": {"unit": None, "ramsdell": None, "frames_agreeing": "0/5", "call": "no-axis"},
      "product": "undetermined (no unit)"},
     "first conversion at 90 ps   |   stacking call no-axis   |   product: undetermined (no unit)"),
    ({"first_conversion_ps": 90.0, "window_complete": True, "stacking_mode_tied": False,
      "stacking": {"unit": "cccchcch", "ramsdell": "24R", "frames_agreeing": "3/5",
                   "call": "disordered_3d"}, "product": "sd"},
     "first conversion at 90 ps   |   stacking unit cccchcch (24R) in 3/5 window frames "
     "(call disordered_3d)   |   product: sd (stacking-disordered)")],
    ids=["none", "undetermined", "no-unit", "call-not-ok"])
def test_page_verdict_line_cases(record, line):
    assert page.verdict_line(record) == line


@pytest.mark.parametrize("kind, n_frames, line", [
    ("fcc", 8, "first conversion at 0 ps   |   product: undetermined (window incomplete)"),
    ("bcc", 22, "no conversion: none within 105 ps")])
def test_page_verdict_of_synthetic_runs(tmp_path, kind, n_frames, line):
    assert page.verdict_line(one.analyse(_run(tmp_path, kind, n_frames))) == line


def test_page_unconverted_bcc_window_frames_show_no_unit(tmp_path):
    _r, data = _page(_run(tmp_path, "bcc", 22), tmp_path)
    win = [s for s in data["snapshots"] if s["kind"] == "window"]
    assert len(win) == 5 and all(s["alpha_frame"] and s["unit"] is None for s in win)
    assert win[0]["label"] == "last 100 ps, frame 1"


def test_page_writes_only_its_output(complete_fcc, tmp_path):
    """--plot writes the page and nothing else: the run folder is as it was, and a bare
    --plot names the page after the run, in the caller's folder."""
    import os
    d, _r = complete_fcc
    before = {p: p.stat().st_mtime_ns for p in d.rglob("*")}
    cwd = tmp_path / "caller"
    cwd.mkdir()
    old = os.getcwd()
    try:
        os.chdir(cwd)
        assert one.main([str(d), "--plot", "--checkpoint", str(tmp_path / "absent.ckpt")]) == 0
    finally:
        os.chdir(old)
    assert [p.name for p in cwd.iterdir()] == ["diagnosis_halpha_s99.png"]
    assert {p: p.stat().st_mtime_ns for p in d.rglob("*")} == before
    assert one.plot_path(str(tmp_path / "x.pdf"), "r") == tmp_path / "x.pdf"
    assert one.plot_path(str(tmp_path) + "/", "r") == tmp_path / "diagnosis_r.png"


def test_page_without_matplotlib_is_refused_before_the_collect_pass(complete_fcc, tmp_path,
                                                                     monkeypatch):
    import sys
    d, _r = complete_fcc
    r, ctx = one._analyse(d)

    def never(*a, **k):
        raise AssertionError("the collect pass ran")
    monkeypatch.setattr(one._census()._sibling("diagnosis"), "collect", never)
    monkeypatch.setitem(sys.modules, "matplotlib", None)
    with pytest.raises(SystemExit, match="one_run: --plot needs matplotlib"):
        one.plot(r, ctx, d, tmp_path / "p.png")


def test_page_frames_are_found_by_their_step(tmp_path):
    """A dump that repeats a frame (a restart's overlap): the frame of a time is the one of its
    step, not the one at its index on the even grid."""
    from entrovamp.es import lammps_frames as lf
    d = _run(tmp_path, "fcc", 8)
    frames = (d / "traj.lammpstrj").read_text().split("ITEM: TIMESTEP\n")[1:]
    (d / "traj.lammpstrj").write_text("".join("ITEM: TIMESTEP\n" + f for f in
                                              frames[:3] + [frames[2]] + frames[3:]))
    dg = one._census()._sibling("diagnosis")
    dump = d / "traj.lammpstrj"
    offs = lf.dump_index(dump)
    assert [lf.read_frame_at(dump, o)[0] for o in offs[2:5]] == [10000, 10000, 15000]
    assert dg.frame_at(dump, offs, 25.0, 5.0, 0, 0.001)[0] == 25000
    with pytest.raises(dg.Missing, match="no frame of step 99000"):
        dg.frame_at(dump, offs, 99.0, 5.0, 0, 0.001)
