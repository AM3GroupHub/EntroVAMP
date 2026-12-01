"""entrovamp.cv.metad == `plumed driver --noatoms` on a seeded random walk of each deck's CVs.

Ported from the authors' research code: the same walk is fed (a) to
:class:`~entrovamp.cv.metad.MetaD` step by step and (b) to PLUMED's `driver --noatoms`,
with each METATOMIC line of a copy of the deck replaced by a READ of the same series.
HILLS and COLVAR must agree row by row. Changed: the six decks are the three GNN decks
written from the experiment's deck configs plus the three latent mlp64
decks of tests/fixtures/es_decks/ (tests/unit/test_cv_metad.py defines them and the walk);
the engine runs on the CPU; the PLUMED copy prints at full precision; a deck whose PRINT
has no FMT is also compared as written, COLVAR text for text; the gridded run also
holds hill centres, walls and CVs to print precision and the heights to the bound the
bias tolerance implies.

Tolerances. PLUMED summing hills directly (GRID_* stripped from its copy): hill centres
1e-12, heights relative HILLS_RTOL, metad.bias BIAS_ATOL_EXACT, walls WALL_ATOL, every
other column 1e-12. Gridded decks are run a second time as written: PLUMED then
evaluates the bias from a splined grid, the engine still sums the hills (no emulation of
PLUMED's grid, by design), and only metad.bias gets the measured grid bound
BIAS_ATOL_GRID. The research check measured 2.68e-5 eV (path_hcp) and 2.14e-5 eV
(path_cubic) over its walk; measured here on 2026-11-15 over this walk (3000 steps,
seed 0, `plumed driver` of PLUMED 2.10, engine on the CPU), max |engine - PLUMED|:

    deck                grid-free PLUMED                gridded PLUMED (as written)
                        metad.bias   height (rel)       metad.bias   height (rel)
    gnn_halpha          1.9e-16      4.4e-16            -- (no grid)
    gnn_path_hcp        2.2e-16      4.4e-16            2.68e-5      4.1e-6
    gnn_path_cubic      3.3e-16      4.4e-16            2.34e-5      6.5e-6
    latent_halpha       2.2e-16      4.4e-16            -- (no grid)
    latent_path_hcp     2.2e-16      4.4e-16            1.95e-5      4.0e-6
    latent_path_cubic   3.3e-16      4.4e-16            2.88e-5      5.1e-6

Hill centres, CVs, COMBINEs and both walls: 0 in every run, gridded or not. The grid
column is PLUMED's spline error (the engine equals grid-free PLUMED to 3e-16), so the
bound 5e-5 eV = 1.5e-3 k_B T at 380 K sits above the largest measured 2.88e-5; the
gridded heights are held to the bound it implies, 5e-5 eV / (k_B T (gamma - 1)) = 1.5e-5
at 380 K. With the package's KB_EV planted in the engine, the grid-free heights move
by 2.3e-8 (relative) and the run fails HILLS_RTOL.

Runs only on opt-in (ENTROVAMP_DATA or ENTROVAMP_PLUMED set): it needs a `plumed`
binary, not the archive. Opted in, a missing binary FAILS. The bare-clone counterparts
below check the PLUMED copy and the walk; tests/unit/test_cv_metad.py pins every convention
the comparison relies on.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from test_cv_metad import DECK_IDS, DT, walk, walk_start, write_deck

from entrovamp.cv.deck import parse_deck
from entrovamp.cv.metad import PLUMED_KB_EV, MetaD

N_STEPS = 3000
HILLS_RTOL = 1e-9
BIAS_ATOL_EXACT = 1e-10      # eV: PLUMED summing hills directly (no GRID_*)
WALL_ATOL = 1e-10            # eV
BIAS_ATOL_GRID = 5e-5        # eV, = 1.5e-3 k_B T at 380 K: PLUMED's own spline error
FULL_FMT = "%22.16f"

needs_plumed = pytest.mark.skipif(
    not (os.environ.get("ENTROVAMP_DATA") or os.environ.get("ENTROVAMP_PLUMED")),
    reason="opt-in (ENTROVAMP_DATA or ENTROVAMP_PLUMED set): runs `plumed driver`; on a "
           "bare clone tests/unit/test_cv_metad.py pins the engine's PLUMED conventions and "
           "this file's test_committed_* check the PLUMED copy and the walk")


def _plumed_binary() -> str:
    plumed = (os.environ.get("ENTROVAMP_PLUMED") or shutil.which("plumed")
              or str(Path(sys.executable).with_name("plumed")))
    assert Path(plumed).is_file(), "no plumed binary: set ENTROVAMP_PLUMED"
    return plumed


def _rewrite(text: str, read_file: str | None = None, fmt: str | None = None) -> str:
    """Deck copy with PRINT STRIDE=1 (and FMT=`fmt` if PRINT has none); with
    `read_file`, each `lab: METATOMIC ...` becomes a READ of `lab` from that file."""
    out = []
    for line in text.splitlines():
        body = line.split("#", 1)[0]
        if re.search(r"\bPRINT\b", body):
            line = re.sub(r"\bSTRIDE=\d+", "STRIDE=1", line)
            if fmt and "FMT=" not in body:
                line = line.split("#", 1)[0].rstrip() + f" FMT={fmt}"
        m = re.match(r"\s*(\w+):\s*METATOMIC\b", body)
        if m and read_file:
            lab = m.group(1)
            line = f"{lab}: READ FILE={read_file} VALUES={lab} IGNORE_FORCES"
        out.append(line)
    return "\n".join(out) + "\n"


def _strip_grid(text: str) -> str:
    return re.sub(r"\s+GRID_(MIN|MAX|BIN|SPACING)=\S+", "", text)


def _read(path):
    """(FIELDS, header lines, float array) of a PLUMED-format file."""
    lines = Path(path).read_text().splitlines()
    head = [ln for ln in lines if ln.startswith("#!")]
    data = np.array([[float(v) for v in ln.split()] for ln in lines if not ln.startswith("#")])
    return head[0].split()[2:], head, data


def _run_engine(spec, names, x, wd):
    md = MetaD(spec, dt_ps=DT, workdir=str(wd))
    for step in range(len(x)):
        vals = md.values({n: torch.tensor(x[step, j], dtype=torch.float64)
                          for j, n in enumerate(names)})
        md.update(step, vals)
    md.close()


def _plumed_on_walk(plumed, wd, text, names, x, fmt=FULL_FMT):
    wd.mkdir()
    with open(wd / "cv_in.dat", "w") as f:
        f.write("#! FIELDS time " + " ".join(names) + "\n")
        f.writelines(f"{i * DT:.6f} " + " ".join(f"{v:.17g}" for v in row) + "\n" for i, row in enumerate(x))
    (wd / "driver.dat").write_text(_rewrite(text, read_file="cv_in.dat", fmt=fmt))
    env = dict(os.environ)
    env.pop("LD_PRELOAD", None)
    r = subprocess.run([plumed, "driver", "--noatoms", "--timestep", str(DT),
                        "--plumed", "driver.dat"], cwd=wd, env=env,
                       capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]


def _diffs(ref_dir, eng_dir, spec, n_steps=N_STEPS, min_hills=100):
    """Structure (headers, shapes, times, sigma, biasf) asserted; max |diff| per column
    returned. Every wall must be active on more than 50 rows of the reference."""
    _, hh_r, h_r = _read(ref_dir / spec.metad.file)
    _, hh_e, h_e = _read(eng_dir / spec.metad.file)
    assert hh_e == hh_r
    assert h_e.shape == h_r.shape and len(h_r) >= min_hills, (h_e.shape, h_r.shape)
    np.testing.assert_array_equal(h_e[:, 0], h_r[:, 0])
    np.testing.assert_array_equal(h_e[:, [2, 4]], h_r[:, [2, 4]])
    cf_r, ch_r, c_r = _read(ref_dir / spec.print.file)
    cf_e, ch_e, c_e = _read(eng_dir / spec.print.file)
    assert ch_e == ch_r and cf_e == ["time"] + spec.print.args
    assert c_e.shape == c_r.shape == (n_steps, 1 + len(spec.print.args))
    np.testing.assert_array_equal(c_e[:, 0], c_r[:, 0])
    d = {"hills.center": np.max(np.abs(h_e[:, 1] - h_r[:, 1])),
         "hills.height_rel": np.max(np.abs(h_e[:, 3] / h_r[:, 3] - 1.0))}
    for j, name in enumerate(cf_r[1:], start=1):
        d[name] = np.max(np.abs(c_e[:, j] - c_r[:, j]))
        if name.endswith(".bias") and name != f"{spec.metad.label}.bias":
            assert (c_r[:, j] > 0).sum() > 50, f"{name} never active: the walk misses it"
    return d


def _tolerance(name, spec, grid=False):
    metad = f"{spec.metad.label}.bias"
    if name == "hills.center":
        return 1e-12
    if name == "hills.height_rel":
        # gridded PLUMED tempers each hill with its splined V: |dV| <= BIAS_ATOL_GRID moves
        # the height by at most that over k_B T (gamma - 1)
        kbt_dt = PLUMED_KB_EV * spec.metad.temp * (spec.metad.biasfactor - 1.0)
        return BIAS_ATOL_GRID / kbt_dt if grid else HILLS_RTOL
    if name == metad:
        return BIAS_ATOL_GRID if grid else BIAS_ATOL_EXACT
    return WALL_ATOL if name.endswith(".bias") else 1e-12


def _summary(d):
    return ", ".join(f"{k} {v:.3g}" for k, v in d.items())


@needs_plumed
@pytest.mark.parametrize("deck_id", DECK_IDS)
def test_archive_engine_matches_plumed_driver(deck_id, tmp_path):
    """Engine == PLUMED summing hills directly; a gridded deck run as written agrees on
    metad.bias to BIAS_ATOL_GRID and on everything else to print precision."""
    plumed = _plumed_binary()
    text = write_deck(deck_id, tmp_path / "deck").read_text()
    eng = tmp_path / "engine"
    eng.mkdir()
    (eng / "deck.dat").write_text(_rewrite(text, fmt=FULL_FMT))
    spec = parse_deck(str(eng / "deck.dat"))
    assert spec.print.stride == 1 and spec.print.fmt == FULL_FMT
    names, x = walk(spec, walk_start(deck_id, spec), N_STEPS)
    _run_engine(spec, names, x, eng)

    _plumed_on_walk(plumed, tmp_path / "plumed", _strip_grid(text), names, x)
    d = _diffs(tmp_path / "plumed", eng, spec)
    print(f"\n{deck_id} vs plumed (no grid): {_summary(d)}")
    for k, v in d.items():
        assert v <= _tolerance(k, spec), (k, v, _tolerance(k, spec))

    if spec.metad.grid:
        _plumed_on_walk(plumed, tmp_path / "plumed_grid", text, names, x)
        d = _diffs(tmp_path / "plumed_grid", eng, spec)
        print(f"{deck_id} vs plumed (grid): {_summary(d)}")
        for k, v in d.items():
            assert v <= _tolerance(k, spec, grid=True), (k, v, _tolerance(k, spec, grid=True))

    if "FMT=" not in next(ln for ln in text.splitlines() if re.match(r"\s*PRINT\b", ln)):
        # PLUMED's default PRINT format (" %f"), compared as text
        raw = tmp_path / "engine_raw"
        raw.mkdir()
        (raw / "deck.dat").write_text(_rewrite(text))
        spec_raw = parse_deck(str(raw / "deck.dat"))
        _run_engine(spec_raw, names, x, raw)
        _plumed_on_walk(plumed, tmp_path / "plumed_raw", _strip_grid(text), names, x, fmt=None)
        assert ((raw / spec_raw.print.file).read_text()
                == (tmp_path / "plumed_raw" / spec_raw.print.file).read_text())


# ------------------------------------------------------------------ bare clone
@pytest.mark.parametrize("deck_id", DECK_IDS)
def test_committed_the_plumed_copy_changes_only_the_cv_source_and_the_print(deck_id, tmp_path):
    """The driver's deck is the deck with METATOMIC -> READ of the same label, PRINT every
    step at full precision; the grid-free copy differs from it only by GRID_*."""
    path = write_deck(deck_id, tmp_path)
    text = path.read_text()
    spec = parse_deck(str(path))
    copy = _rewrite(text, read_file="cv_in.dat", fmt=FULL_FMT)
    reads = re.findall(r"^(\w+): READ FILE=cv_in.dat VALUES=(\w+) IGNORE_FORCES$", copy, re.MULTILINE)
    assert [a for a, b in reads] == [b for a, b in reads] == spec.inputs
    assert not re.search(r"^\s*\w+:\s*METATOMIC", copy, re.MULTILINE)
    for old, new in zip(text.splitlines(), copy.splitlines()):
        if re.match(r"\s*\w+:\s*METATOMIC\b", old):
            continue
        if re.match(r"\s*PRINT\b", old):
            assert "STRIDE=1" in new and "FMT=" in new
            assert re.sub(r"STRIDE=\d+|FMT=\S+", "", old).split() == \
                re.sub(r"STRIDE=\d+|FMT=\S+", "", new).split()
            continue
        assert old == new
    stripped = _strip_grid(copy)
    assert ("GRID_" in copy) == spec.metad.grid and "GRID_" not in stripped
    assert re.sub(r"\s+GRID_\w+=\S+", "", copy) == stripped
    eng = tmp_path / "eng.dat"
    eng.write_text(_rewrite(text, fmt=FULL_FMT))
    spec_e = parse_deck(str(eng))
    assert (spec_e.inputs, spec_e.combines, spec_e.walls, spec_e.metad) == \
        (spec.inputs, spec.combines, spec.walls, spec.metad)


@pytest.mark.parametrize("deck_id", DECK_IDS)
def test_committed_the_walk_stays_on_the_grid_and_hits_both_walls(deck_id, tmp_path):
    """PLUMED aborts off its grid, and a wall the walk never reaches is not compared."""
    spec = parse_deck(str(write_deck(deck_id, tmp_path)))
    names, x = walk(spec, walk_start(deck_id, spec), N_STEPS)
    vals = {n: x[:, j] for j, n in enumerate(names)}
    for lab, c in spec.combines.items():
        vals[lab] = sum(k * (vals[a] - p) for a, k, p in zip(c.args, c.coeffs, c.params))
    s = vals[spec.metad.arg]
    assert np.ptp(s) > 10 * spec.metad.sigma                  # the hills spread out
    if spec.metad.grid:
        assert s.min() >= spec.metad.grid_min + 10 * spec.metad.sigma - 1e-12
        assert s.max() <= spec.metad.grid_max - 10 * spec.metad.sigma + 1e-12
    for w in spec.walls:
        u = vals[w.arg] - w.at
        active = (u > 0) if w.kind == "upper" else (u < 0)
        assert active.sum() > 50, (w.label, active.sum())
