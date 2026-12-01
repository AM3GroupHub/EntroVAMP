"""experiments/es_agi/analysis/stacking.py: the stacking classifier, ported exactly.

The paper assigns every biased AgI run to beta, gamma, stacking-disordered or none from
the h/c repeat unit this classifier reads, so the port is held to the research function
bit for bit, not to a tolerance.

Bare clone (``test_committed_*``):
  * system.yaml's ``es.stacking`` block is the research module's literals;
  * the selftest: ideal fcc, hcp and a ``cchh`` 4-layer cell, and the {100} trap;
  * no float literal of stacking.py is a threshold of system.yaml, and a mutated
    threshold changes the answer (so the code really reads it);
  * ``canon`` / ``polytype`` on the units the records carry;
  * the golden fixture: six archived runs (five window frames each), reduced to their
    iodine coordinates and cells, with the research module's own dicts, computed in
    the package interpreter. The port reproduces every frame dict and every verdict, floats bitwise, and the
    research verdicts are the campaign's archived records. Bitwise holds on the build
    the fixture names (numpy and freud versions in its header); the research module
    itself moves in the last bits between numpy builds (measured, see the header's
    ``bitwise_under``), so on any other build the verdicts are compared by
    :func:`other_build_problems` (outcome exact, units by ``unit_class``, floats to a
    measured tolerance), and that branch is also run here, forced;
  * ``unit_class``, the paper's direction-free name of a unit.
"""
from __future__ import annotations

import ast
import copy
import functools
import json
import math
from pathlib import Path

import numpy as np
import pytest
import yaml

from _es import load_analysis

REPO = Path(__file__).resolve().parents[2]
EXP = REPO / "experiments" / "es_agi"
MODULE = EXP / "analysis" / "stacking.py"
SPEC = yaml.safe_load((EXP / "system.yaml").read_text())
CFG = SPEC["es"]["stacking"]
FIXTURE = REPO / "tests" / "fixtures" / "es_agi_stacking_golden.json"

st = load_analysis("es_agi", "stacking")

#: The research module's literals (the authors' research code).
THRESHOLDS = {
    "type_framework": 2, "d_min": 3.45, "d_max": 4.20, "g_min": 1.35, "g_max": 1.85,
    "g_par_max": 0.30, "consist": 0.08, "inplane_ok": 0.70, "layer_min": 0.35,
    "dev_ok": 0.22, "hkl_max": 10, "min_purity_ok": 0.60, "agree_frac": 0.6,
    "window_start_ps": 5.0, "window_end_ps": 50.0, "window_frames": 5,
    "unconverted_window_ps": 100.0,
}

#: The recorded verdict of each golden run, transcribed from the stacking records of the
#: authors' research code (the 32 first arms; halpha_s2, halpha_s20; halpha_s18).
RECORDS = {
    "halpha_s20": {"call": "ok", "repeat_unit_seen": "h", "ramsdell": "2H",
                   "h_fraction": 1.0, "frames_agreeing": "5/5"},
    "halpha_s2": {"call": "ok", "repeat_unit_seen": "c", "ramsdell": "3C",
                  "h_fraction": 0.0, "frames_agreeing": "5/5",
                  "layering": 0.9192936958526415, "inplane": 0.9241833151488436,
                  "min_purity": 0.7651198395100833, "phase_dev": 0.13994043687677166},
    "path_hcp_s18": {"call": "ok", "repeat_unit_seen": "cchh", "ramsdell": "12R",
                     "zhdanov": "(3 1)", "h_fraction": 0.5, "frames_agreeing": "5/5",
                     "layering": 0.9239281297117978, "inplane": 0.9321295746576281,
                     "min_purity": 0.7900069013112491,
                     "phase_dev": 0.10538066307607852},
    "halpha_s18": {"call": "ok", "repeat_unit_seen": "ccchchhh", "ramsdell": "24R",
                   "zhdanov": "(4 2 1 1)", "h_fraction": 0.5, "frames_agreeing": "5/5",
                   "min_purity": 0.7237903225806452, "phase_dev": 0.17424195933717757,
                   "inplane": 0.9315907381405951},
    "path_hcp_s7": {"call": "disordered_3d", "repeat_unit_seen": "cccchcch",
                    "repeat_unit": None, "ramsdell": "24R", "zhdanov": "(5 3)",
                    "h_fraction": 0.25, "frames_agreeing": "5/5",
                    "layering": 0.895560498386889, "inplane": 0.9111048906693338,
                    "min_purity": 0.5875, "phase_dev": 0.23060620269797033},
    "path_hcp_s20": {"call": "axis-not-close-packed", "repeat_unit_seen": "c",
                     "repeat_unit": None, "ramsdell": "3C", "h_fraction": 0.0,
                     "frames_agreeing": "4/5", "layering": 0.8893641532387792,
                     "inplane": 0.6034677600783277, "min_purity": 0.5244321206743567,
                     "phase_dev": 0.4433527375487888},
}
VERDICT_KEYS = ("call", "layering", "inplane", "min_purity", "phase_dev", "h_fraction",
                "layers_per_repeat", "zhdanov", "ramsdell", "repeat_unit",
                "repeat_unit_seen", "frames_agreeing")


def same(a, b, where="") -> list[str]:
    """Every difference between two JSON-like objects; floats compared BITWISE.

    A float equals a float only when the two doubles are identical (NaN equals NaN);
    an int never equals a float, a tuple is a list (JSON has no tuples).
    """
    if isinstance(a, tuple):
        a = list(a)
    if isinstance(b, tuple):
        b = list(b)
    if isinstance(a, dict) and isinstance(b, dict):
        out = [f"{where}: keys {sorted(set(a) ^ set(b))}"] if set(a) != set(b) else []
        for k in sorted(set(a) & set(b)):
            out += same(a[k], b[k], f"{where}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{where}: length {len(a)} != {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in same(x, y, f"{where}[{i}]")]
    if isinstance(a, float) and isinstance(b, float):
        if (math.isnan(a) and math.isnan(b)) or a == b:
            return []
        return [f"{where}: {a!r} != {b!r}"]
    if type(a) is not type(b) or a != b:
        return [f"{where}: {a!r} ({type(a).__name__}) != {b!r} ({type(b).__name__})"]
    return []


def _build() -> tuple[str, str]:
    import freud
    return np.__version__, freud.__version__


def jsonable(obj):
    """What a JSON round trip would make of ``obj`` (numpy scalars -> Python)."""
    return json.loads(json.dumps(obj, default=float))


# ------------------------------------------------------------------ bare clone
def test_committed_the_stacking_block_is_the_research_modules_literals():
    assert CFG == THRESHOLDS
    assert all(type(CFG[k]) is type(v) for k, v in THRESHOLDS.items())


def test_committed_selftest_passes():
    """The research selftest, plus the cchh 4-layer cell the research one lacked."""
    assert st.selftest() == 0

    cell, pts = st._fcc(7.0)
    ax = st.find_axis(cell, pts, CFG)
    assert f"{ax['d']:.2f}" == "4.04" and f"{ax['inplane']:.2f}" == "1.00"
    sq = [c for c in ax["candidates"] + ax["rejected"] if abs(c["d"] - 3.50) < 0.05]
    assert sq, "the {100} family must be in the scan, or the trap is not tested"
    assert f"{sq[0]['inplane']:.2f}" == "0.00" and sq[0]["layering"] > 0.9
    assert sq[0]["score"] < 1e-9 < ax["score"]       # in-plane ~6e-11: square, not six-fold
    st_ = st.layer_stack(cell, pts, ax, CFG)
    assert st.canon(st_["jagodzinski"]) == "c"

    a = 4.676
    cell, pts = st._hcp(a, 2 * a * math.sqrt(2 / 3))
    ax = st.find_axis(cell, pts, CFG)
    assert f"{ax['d']:.2f}" == "3.82" and f"{ax['inplane']:.2f}" == "1.00"
    assert st.canon(st.layer_stack(cell, pts, ax, CFG)["jagodzinski"]) == "h"

    cell, pts = st._cchh(a)
    ax = st.find_axis(cell, pts, CFG)
    assert ax["found"] and ax["layers_per_repeat"] == 4
    s = st.layer_stack(cell, pts, ax, CFG)
    assert s["lattice_periodic"] and not s["adjacent_clash"]
    assert st.canon(s["jagodzinski_cyclic"] * 2, 4) == "cchh"
    assert st.canon(s["jagodzinski"], 4) == "cchh"
    assert st.polytype("cchh")["ramsdell"] == "12R"


def _float_literals(path: Path) -> list[tuple[int, float]]:
    """Every float constant in a module, docstrings excluded (they are str anyway)."""
    tree = ast.parse(path.read_text())
    return [(n.lineno, n.value) for n in ast.walk(tree)
            if isinstance(n, ast.Constant) and type(n.value) is float]


#: Geometry literals of the source that happen to equal a threshold's value, by name:
#: (value, the exact source text of the line that holds it). Only these may coincide.
GEOMETRY_LITERALS = {
    "six-fold partner windows, degrees (the 50-degree edge equals window_end_ps)":
        (50.0, "for lo, hi in ((50.0, 70.0), (110.0, 130.0)):"),
}


def test_committed_every_threshold_comes_from_system_yaml():
    """No float literal of the port equals a float threshold, and the code reads them.

    Integer keys (type_framework, hkl_max, window_frames) are counts and a type id; a
    float literal such as 2.0 in ``2.0 * math.pi`` is not one of them, so the scan is
    over the float-valued thresholds. A coincidence is allowed only for a named geometry
    literal of the source, on its own source line (``GEOMETRY_LITERALS``).
    """
    lines = MODULE.read_text().splitlines()
    floats = {k: v for k, v in CFG.items() if type(v) is float}
    hits = [(line, v, k) for line, v in _float_literals(MODULE)
            for k, t in floats.items() if v == t]
    allowed = [(line, v, k) for line, v, k in hits
               if any(v == gv and lines[line - 1].strip() == text
                      for gv, text in GEOMETRY_LITERALS.values())]
    assert [h for h in hits if h not in allowed] == [], \
        f"thresholds written into stacking.py: {hits}"
    # every allowlist entry is still used, on exactly one line
    for name, (gv, text) in GEOMETRY_LITERALS.items():
        assert sum(ln.strip() == text for ln in lines) == 1, name
    assert len(allowed) == len(GEOMETRY_LITERALS)
    assert _float_literals(MODULE), "the scan found no float at all: it is not looking"

    # the code reads the threshold: with CONSIST shut, the fcc cell of the selftest
    # (where {111} and {100} both sit in the spacing window) has no close-packed axis
    cell, pts = st._fcc(7.0)
    base = st.find_axis(cell, pts, CFG)
    spec = copy.deepcopy(SPEC)
    spec["es"]["stacking"]["consist"] = 0.0
    shut = st.find_axis(cell, pts, spec["es"]["stacking"])
    assert base["found"] and not shut["found"]
    # the {111} family is now among the rejected; before, only {100} was
    assert not [c for c in base["rejected"] if abs(c["d"] - 4.04) < 0.01]
    assert [c for c in shut["rejected"] if abs(c["d"] - 4.04) < 0.01]
    # and the window: a different window_end_ps moves the frames that are read
    spec["es"]["stacking"]["window_end_ps"] = 20.0
    assert st.window_times(100.0, 1000.0, spec["es"]["stacking"])[-1] == 120.0
    assert st.window_times(100.0, 1000.0, CFG)[-1] == 150.0


def test_committed_canon_and_polytype_on_the_units_of_the_records():
    assert st.canon("cchhcchh", 4) == "cchh"
    assert st.canon("hhcchhcc", 4) == "cchh"          # lowest rotation
    assert st.canon("cchhc", 4) is None                # period 4 not shown twice
    assert st.canon("cc?c", 4) is None and st.canon(None, 4) is None
    assert st.polytype("cchh") == {"zhdanov": "(3 1)", "ramsdell": "12R"}
    assert st.polytype("h") == {"zhdanov": "(1 1)", "ramsdell": "2H"}
    assert st.polytype("c") == {"zhdanov": "(inf)", "ramsdell": "3C"}
    assert st.polytype("cccccchh")["ramsdell"] == "8H"
    assert st.polytype("ch")["ramsdell"] == "4H"
    assert st.polytype(None) == {"zhdanov": None, "ramsdell": None}
    for arm, rec in RECORDS.items():
        pt = st.polytype(rec["repeat_unit_seen"])
        assert pt["ramsdell"] == rec["ramsdell"], arm
        if "zhdanov" in rec:
            assert pt["zhdanov"] == rec["zhdanov"], arm


def test_committed_window_times_are_the_research_windows():
    cfg = CFG
    assert st.window_times(90.0, 1000.0, cfg) == list(np.linspace(95.0, 140.0, 5))
    assert st.window_times(None, 1000.0, cfg) == list(np.linspace(900.0, 999.0, 5))
    # a conversion close to the end is clipped one ps before the end
    assert st.window_times(980.0, 1000.0, cfg) == list(np.linspace(985.0, 999.0, 5))
    assert all(type(t) is float for t in st.window_times(90.0, 1000.0, cfg))


def _write_dump(path: Path, cell6, pts, steps) -> Path:
    """A LAMMPS text dump of ``pts`` (all type 2) at each of ``steps``, triclinic bounds."""
    lx, ly, lz, xy, xz, yz = (float(c) for c in cell6)
    pts = [(float(x), float(y), float(z)) for x, y, z in pts]
    lo = min(0.0, xy, xz, xy + xz)
    hi = max(0.0, xy, xz, xy + xz)
    with open(path, "w") as fh:
        for s in steps:
            fh.write(f"ITEM: TIMESTEP\n{s}\nITEM: NUMBER OF ATOMS\n{len(pts)}\n"
                     "ITEM: BOX BOUNDS xy xz yz pp pp pp\n"
                     f"{lo!r} {lx + hi!r} {xy!r}\n{min(0.0, yz)!r} {ly + max(0.0, yz)!r} "
                     f"{xz!r}\n0.0 {lz!r} {yz!r}\nITEM: ATOMS id type xu yu zu\n")
            for i, (x, y, z) in enumerate(pts, 1):
                fh.write(f"{i} 2 {x!r} {y!r} {z!r}\n")
    return path


def _one_frame_spec(t_end: float) -> tuple[dict, float]:
    """A spec whose window is ONE frame, 0.2 ps into a dump of 0.1 ps spacing."""
    spec = copy.deepcopy(SPEC)
    spec["es"]["stacking"].update(window_frames=1, unconverted_window_ps=t_end - 0.2)
    return spec, t_end


def test_committed_stacking_record_reads_a_synthetic_dump(tmp_path):
    """The control for the two refusals below: a uniform dump of ideal 2H reads ``h``."""
    a = 4.676
    cell, pts = st._hcp(a, 2 * a * math.sqrt(2 / 3))
    spec, t_end = _one_frame_spec(1.2)               # reads t ~ 0.2 ps = frame 2
    good = st.stacking_record(_write_dump(tmp_path / "ok.lammpstrj", cell, pts,
                                          [0, 100, 200, 300]), None, t_end, spec)
    assert good["times"] == st.window_times(None, t_end, spec["es"]["stacking"])
    assert len(good["times"]) == 1 and abs(good["times"][0] - 0.2) < 1e-12
    assert [f["t_ps"] for f in good["frames"]] == [2 * 0.1]
    assert good["frames"][0]["ok"] and good["verdict"]["repeat_unit_seen"] == "h"


def test_committed_stacking_record_refuses_a_single_frame_dump(tmp_path):
    a = 4.676
    cell, pts = st._hcp(a, 2 * a * math.sqrt(2 / 3))
    spec, t_end = _one_frame_spec(1.2)
    with pytest.raises(ValueError, match="at least two"):
        st.stacking_record(_write_dump(tmp_path / "one.lammpstrj", cell, pts, [0]),
                           None, t_end, spec)


def test_committed_stacking_record_refuses_a_non_uniform_dump(tmp_path):
    a = 4.676
    cell, pts = st._hcp(a, 2 * a * math.sqrt(2 / 3))
    spec, t_end = _one_frame_spec(1.2)               # frame 2 should be step 200
    with pytest.raises(ValueError, match="not uniform"):
        st.stacking_record(_write_dump(tmp_path / "gap.lammpstrj", cell, pts,
                                       [0, 100, 250, 350]), None, t_end, spec)


def test_committed_unit_class_is_the_direction_free_name():
    """The research code's ``unit_class``: lowest rotation of the unit or of its reverse."""
    uc = st.unit_class
    assert uc("ccchhhch") == uc("ccchchhh") == "ccchchhh"      # a mirror pair
    assert uc("cchhchch") == "cchchchh"                         # Zhdanov 3122 vs 3221
    assert uc("h") == "h" and uc("hh") == "hh" and uc("c") == "c" and uc("cccc") == "cccc"
    assert uc(None) is None and uc("") == ""
    rng = np.random.default_rng(0)
    for _ in range(20):
        u = "".join(rng.choice(["c", "h"], size=int(rng.integers(1, 10))))
        k = uc(u)
        assert uc(k) == k                                       # idempotent
        assert all(uc(u[i:] + u[:i]) == k for i in range(len(u)))
        assert uc(u[::-1]) == k
        assert len(k) == len(u) and sorted(k) == sorted(u)
    # canon stays rotation-only, as the research module has it
    assert st.canon("ccchhhchccchhhch", 8) == "ccchhhch" != "ccchchhh"


#: The verdict's floats on a numpy / freud build other than the fixture's. Measured
#: 2026-11-16: the research module on the fixture's 30 frames under numpy 2.5.3 / freud
#: 3.6.1 (the fixture) and numpy 2.5.1 / freud 3.5.0 (the research environment): max
#: |difference| 2.2e-16 (layering, halpha_s18), max relative 9.2e-16 (phase_dev,
#: halpha_s20) -- a few ulp; inplane, min_purity, h_fraction identical. Cause: numpy's
#: exp and mean reductions round differently between builds (freud feeds only the
#: discrete a-CNA labels). Held at rel 1e-12: three decades of room for builds not
#: measured, and ten decades inside the closest verdict float's distance to its
#: threshold here (path_hcp_s7 phase_dev 0.2306 against dev_ok 0.22, relative 5e-2).
VERDICT_FLOATS = ("layering", "inplane", "min_purity", "phase_dev", "h_fraction")
OTHER_BUILD_REL = 1e-12


def other_build_problems(got: dict, want: dict, where: str) -> list[str]:
    """The verdict rule on another build: the outcome exactly, units by class, floats close.

    ``zhdanov`` and the unit strings themselves are not compared: across builds the axis
    can come back as -q (one frame of halpha_s2, measured), and reading the ring the other
    way mirrors the unit -- and its Zhdanov symbol -- while the stacking is the same.
    """
    out = [f"{where}/{k}: {got[k]!r} != {want[k]!r}"
           for k in ("call", "frames_agreeing", "layers_per_repeat", "ramsdell")
           if got[k] != want[k]]
    for k in ("repeat_unit_seen", "repeat_unit"):
        if (got[k] is None) != (want[k] is None) or \
                st.unit_class(got[k]) != st.unit_class(want[k]):
            out.append(f"{where}/{k}: class {st.unit_class(got[k])!r} != "
                       f"{st.unit_class(want[k])!r}")
    for k in VERDICT_FLOATS:
        a, b = got[k], want[k]
        if not ((math.isnan(a) and math.isnan(b))
                or math.isclose(a, b, rel_tol=OTHER_BUILD_REL, abs_tol=0.0)):
            out.append(f"{where}/{k}: {a!r} vs {b!r} beyond rel {OTHER_BUILD_REL}")
    return out


def _rows(cell6) -> np.ndarray:
    """``(lx, ly, lz, xy, xz, yz)`` -> the (3, 3) row lattice vectors a = (lx, 0, 0),
    b = (xy, ly, 0), c = (xz, yz, lz) of a LAMMPS restricted-triclinic cell: the form
    ``lammps_frames.read_frame_at`` returns, so the port's frame path is the one used."""
    lx, ly, lz, xy, xz, yz = cell6
    return np.array([[lx, 0.0, 0.0], [xy, ly, 0.0], [xz, yz, lz]], dtype=np.float64)


@functools.lru_cache(maxsize=1)
def _port_on_the_fixture() -> dict:
    """The port on every fixture frame (computed once per session): arm -> (frames, verdict)."""
    gold = json.loads(FIXTURE.read_text())
    out = {}
    for arm, case in gold["cases"].items():
        frames = []
        for inp in case["inputs"]:
            iod = np.asarray(inp["iod"], dtype=np.float64)
            types = np.full(len(iod), CFG["type_framework"], dtype=np.int64)
            got = st.analyse_frame(_rows(inp["cell"]), types, iod, CFG)
            got["t_ps"] = inp["t_ps"]
            frames.append(got)
        out[arm] = (frames, st.verdict(frames, CFG))
    return out


def _check_golden(build: tuple[str, str]) -> str:
    """Compare the port with the fixture under ``build``; returns the branch that ran."""
    gold = json.loads(FIXTURE.read_text())
    head = gold["header"]
    fixture_build = (head["numpy"], head["freud"])
    branch = "bitwise" if build == fixture_build else "other-build"
    tag = (f"[{branch} branch: numpy/freud {build}; bitwise equality is claimed only "
           f"under the fixture's build {fixture_build}]")
    assert set(gold["cases"]) == set(RECORDS)
    port = _port_on_the_fixture()
    for arm, case in gold["cases"].items():
        assert st.window_times(case["t_conv"], case["t_end"], CFG) == case["times"], arm
        assert len(case["inputs"]) == len(case["frames"]) == 5, arm
        frames, v = port[arm]
        assert tuple(v) == VERDICT_KEYS
        if branch == "bitwise":
            for got, want in zip(frames, case["frames"]):
                diff = same(jsonable(got), want, f"{arm}@{want['t_ps']}")
                assert not diff, tag + "\n" + "\n".join(diff[:20])
            diff = same(jsonable(v), case["verdict"], f"{arm}/verdict")
        else:
            # no frame-level comparison: the sign of a frame's axis can flip
            diff = other_build_problems(jsonable(v), case["verdict"], f"{arm}/verdict")
        assert not diff, tag + "\n" + "\n".join(diff)
        # the research verdict on these frames is the archived record
        for k, want in RECORDS[arm].items():
            assert same(case["verdict"][k], want, f"{arm}/{k}") == []
    return branch


def test_committed_the_golden_frames_reproduce():
    """Every archived frame of the fixture: the port's dicts ARE the research module's.

    Bitwise is a claim about one build: the research module itself moves in the last
    bits between numpy builds (fixture header ``bitwise_under``). On the fixture's build
    (numpy and freud versions in its header) every frame dict and verdict is compared
    bit for bit; on any other, the verdicts by :func:`other_build_problems`.
    """
    assert FIXTURE.stat().st_size <= 1_000_000
    head = json.loads(FIXTURE.read_text())["header"]
    # the fixture's own record of where it was made (a constant of a committed file)
    assert head["impl"] == "research" and "research code" in head["source"]
    branch = _check_golden(_build())
    print(f"golden: {branch} branch under numpy/freud {_build()}")


def test_committed_the_other_build_branch_runs_and_bites():
    """The other-build branch, forced on this build, and the rule it applies."""
    assert _check_golden(("0.0.0-forced", "0.0.0-forced")) == "other-build"
    want = json.loads(FIXTURE.read_text())["cases"]["halpha_s18"]["verdict"]
    assert other_build_problems(dict(want), want, "x") == []
    mirrored = dict(want, repeat_unit="ccchhhch", repeat_unit_seen="ccchhhch",
                    zhdanov="(3 1 1 3)", phase_dev=want["phase_dev"] * (1 + 4e-16))
    assert other_build_problems(mirrored, want, "x") == []
    for bad in (dict(want, call="ok-noisy"), dict(want, repeat_unit_seen="cchhcchh"),
                dict(want, repeat_unit=None), dict(want, frames_agreeing="4/5"),
                dict(want, phase_dev=want["phase_dev"] * (1 + 1e-9))):
        assert other_build_problems(bad, want, "x"), bad
