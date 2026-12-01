"""Two opt-in config keys of ``entropy`` and ``diagnose``: ``probs_file`` and ``traj_start``.

``probs_file`` names the probability cache instead of letting the reader take the
newest ``*.npz`` of the run folder: a run folder linked from an archive can hold
several encodings (another checkpoint, another frame set), and the newest is not
always the one an analysis was made from.

``traj_start`` says at which frame of the trajectory the labels begin: label row
``t`` belongs to trajectory frame ``traj_start + t``. An encoding made from the tail
of a run (the Li3PS4 alpha 300 K chain was encoded from 1.5 ns on, while the run's
files start at 0) is then read against the run's own files in order, and the frame
count is still checked: the files must hold exactly ``traj_start`` + rows frames.

Bare clone: the bundled ``data/tiny`` cache, cut and split in ``tmp_path``.
"""
from __future__ import annotations

import os
import shutil
import time
from pathlib import Path

import numpy as np
import pytest

from entrovamp.data import EncodeCache
from entrovamp.diagnose import format_diagnosis_log, run_diagnose
from entrovamp.entropy.pipeline import run_entropy

REPO = Path(__file__).resolve().parents[2]
TINY = REPO / "data" / "tiny" / "agi_hcp_400K"
START = 50          # the labels below start at frame 50 of the 182-frame trajectory


def _chunks(tmp_path: Path) -> list[Path]:
    d = np.load(TINY / "traj.npz")
    pos = d["positions"].reshape(len(d["positions"]), -1)
    out = []
    for i, sl in enumerate((slice(0, 100), slice(100, None))):
        p = tmp_path / f"traj_c{i + 1}.npz"
        np.savez(p, positions=pos[sl], cells=d["cells"][sl],
                 atomic_numbers=d["atomic_numbers"])
        out.append(p)
    return out


def _tail_run(tmp_path: Path, start: int = START) -> Path:
    """A run folder whose labels are the tiny cache's rows ``start:``."""
    run = tmp_path / "run"
    (run / "encode_cache").mkdir(parents=True)
    with np.load(TINY / "probs.npz") as d:
        arrays = {k: d[k] for k in d.files}
    for k in list(arrays):
        if k.startswith("probs__"):
            arrays[k] = arrays[k][start:]
    arrays["traj_lengths"] = np.array([182 - start])
    np.savez(run / "encode_cache" / "encode_tail.npz", **arrays)
    return run


# ── EncodeCache(traj_start=) ─────────────────────────────────────────────────

def test_labels_from_a_later_frame_are_paired_with_that_frames_geometry(tmp_path):
    run = _tail_run(tmp_path)
    cache = EncodeCache(run, traj_file=_chunks(tmp_path), traj_start=START,
                        element="Ag")
    d = np.load(TINY / "traj.npz")
    ag = np.flatnonzero(d["atomic_numbers"] == 47)
    assert cache.n_frames == 182 - START
    np.testing.assert_array_equal(cache.positions,
                                  d["positions"][START:][:, ag, :].astype(np.float64))
    np.testing.assert_array_equal(cache.cell, d["cells"][START:].astype(np.float64))
    assert cache.traj_start == START


def test_the_same_labels_without_the_start_are_refused_by_the_frame_count(tmp_path):
    """The trap the key exists for: the run's files hold more frames than the labels.
    Without ``traj_start`` the list is refused, never cut to the overlap."""
    run = _tail_run(tmp_path)
    with pytest.raises(ValueError, match=r"182 frames.*132 rows"):
        EncodeCache(run, traj_file=_chunks(tmp_path), element="Ag").n_frames


def test_a_wrong_start_is_refused_by_the_frame_count(tmp_path):
    run = _tail_run(tmp_path)
    cache = EncodeCache(run, traj_file=_chunks(tmp_path), traj_start=START - 1,
                        element="Ag")
    with pytest.raises(ValueError, match="traj_start"):
        cache.n_frames


@pytest.mark.parametrize("bad", [-1, 1.5, "50", True])
def test_a_start_that_is_not_a_frame_index_is_refused(tmp_path, bad):
    run = _tail_run(tmp_path)
    with pytest.raises(ValueError, match="traj_start"):
        EncodeCache(run, traj_file=_chunks(tmp_path), traj_start=bad, element="Ag")


def test_a_start_without_a_file_list_is_refused(tmp_path):
    """One file keeps its overlap rule; a start on it would be checked against
    nothing, so the start is for an explicit list only."""
    run = _tail_run(tmp_path)
    with pytest.raises(ValueError, match="traj_start"):
        EncodeCache(run, traj_file=TINY / "traj.npz", traj_start=START, element="Ag")


def test_start_zero_is_the_default_behaviour(tmp_path):
    run = tmp_path / "plain"
    run.mkdir()
    shutil.copy(TINY / "probs.npz", run / "probs.npz")
    a = EncodeCache(run, traj_file=_chunks(tmp_path), element="Ag")
    b = EncodeCache(run, traj_file=_chunks(tmp_path), traj_start=0, element="Ag")
    assert a.n_frames == b.n_frames == 182 and a.traj_start == b.traj_start == 0
    np.testing.assert_array_equal(a.positions, b.positions)


# ── run_entropy / run_diagnose: probs_file and traj_start ────────────────────

def _two_encodings(tmp_path: Path) -> tuple[Path, Path, Path]:
    """A run folder with the tail encoding and, written after it, a DIFFERENT one."""
    run = _tail_run(tmp_path)
    named = run / "encode_cache" / "encode_tail.npz"
    newer = run / "encode_cache" / "encode_other.npz"
    with np.load(named) as d:
        arrays = {k: d[k] for k in d.files}
    arrays["probs__Ag"] = np.roll(arrays["probs__Ag"], 1, axis=-1)   # other labels
    np.savez(newer, **arrays)
    old = time.time() - 100
    os.utime(named, (old, old))
    return run, named, newer


def test_run_entropy_reads_the_named_probs_file_not_the_newest(tmp_path):
    run, named, newer = _two_encodings(tmp_path)
    chunks = _chunks(tmp_path)
    base = {"run_dir": str(run / "encode_cache"), "element": "Ag",
            "traj_file": [str(c) for c in chunks], "traj_start": START,
            "sieve_frames": 60, "skip_frames": 30, "m": 12}
    got = run_entropy({**base, "probs_file": str(named)})
    newest = run_entropy({**base, "probs_file": str(newer)})
    implicit = run_entropy(base)
    # the report names the labels file (no directory: no machine path in a report)
    assert got["probs_file"] == named.name and got["traj_start"] == START
    assert implicit["probs_file"] == newer.name        # newest wins, and says so
    assert implicit["S_pool"] == newest["S_pool"]
    # the same cache read directly gives the same labels
    direct = EncodeCache(run, probs_file=named, traj_file=chunks, traj_start=START,
                         element="Ag")
    assert got["T"] == direct.n_frames - 30
    assert got["window"] == [30, 182 - START, 1]


def test_run_entropy_without_the_start_refuses_the_tail_encoding(tmp_path):
    run, named, _ = _two_encodings(tmp_path)
    with pytest.raises(ValueError, match="rows of labels"):
        run_entropy({"run_dir": str(run), "element": "Ag", "probs_file": str(named),
                     "traj_file": [str(c) for c in _chunks(tmp_path)],
                     "sieve_frames": 60, "skip_frames": 30, "m": 12})


def test_a_probs_file_relative_to_the_run_folders_encode_cache(tmp_path):
    """The grid names the probability cache by its file name; it is looked up in the
    run folder's ``encode_cache/``, where the linker puts it."""
    run, named, _ = _two_encodings(tmp_path)
    rep = run_entropy({"run_dir": str(run), "element": "Ag", "probs_file": named.name,
                       "traj_file": [str(c) for c in _chunks(tmp_path)],
                       "traj_start": START, "sieve_frames": 60, "skip_frames": 30,
                       "m": 12})
    assert rep["probs_file"] == named.name     # the report names the file it read


def test_a_relative_probs_file_falls_back_to_the_data_root(tmp_path, monkeypatch):
    """Not in the run folder's encode_cache/: the path is resolved under the data root,
    like every other relative path of a config; found nowhere, the error names both."""
    run, named, _ = _two_encodings(tmp_path)
    root = tmp_path / "root"
    (root / "enc").mkdir(parents=True)
    shutil.copy(named, root / "enc" / "elsewhere.npz")
    monkeypatch.setenv("ENTROVAMP_DATA", str(root))
    cfg = {"run_dir": str(run), "element": "Ag",
           "traj_file": [str(c) for c in _chunks(tmp_path)], "traj_start": START,
           "sieve_frames": 60, "skip_frames": 30, "m": 12}
    rep = run_entropy({**cfg, "probs_file": "enc/elsewhere.npz"})
    assert rep["probs_file"] == "elsewhere.npz"    # read from under the data root
    with pytest.raises(FileNotFoundError) as err:
        run_entropy({**cfg, "probs_file": "enc/missing.npz"})
    msg = str(err.value)
    assert str(run / "encode_cache" / "enc" / "missing.npz") in msg
    assert str(root / "enc" / "missing.npz") in msg


def test_run_diagnose_reads_the_same_probs_file_and_start(tmp_path):
    run, named, _ = _two_encodings(tmp_path)
    (run / "diagnose").mkdir()
    rep = run_diagnose({"run_dir": str(run), "element": "Ag",
                        "probs_file": named.name, "traj_start": START,
                        "traj_file": [str(c) for c in _chunks(tmp_path)],
                        "sieve_frames": 60, "skip_frames": 30})
    assert rep["probs_file"] == str(named)
    assert rep["trajectory"]["traj_start"] == START
    assert rep["n_frames_cached"] == 182 - START
    log = format_diagnosis_log(rep)
    assert str(named) in log and f"trajectory frame {START}" in log
