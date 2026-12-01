"""The streamed S_vib path: a segment-averaged spectrum without loading the record.

With `segment_frames` set, the svib driver reads the dump frame by frame
(`entrovamp.data.LammpsFrameStream`) and accumulates the segment-averaged spectrum
(`entrovamp.thermo.SegmentedSpectrum`) one segment at a time, so its memory is one
segment instead of the whole record. It must be the SAME computation as loading the
record and calling `vacf_vdos(..., segment_frames=N)`: the stream yields the frames
`parse_lammps_chunks` would, and the accumulator gives the spectrum `vacf_vdos` would:
the energy axis bit for bit, g to 1e-12 of the spectrum's peak (the tail bins differ at
~6e-22 absolute, from numpy's alignment-dependent sum over atoms), the dropped
remainder and the segment count exactly.
"""
from pathlib import Path

import numpy as np
import pytest

from entrovamp.svib import run_svib, svib_from_trajectory
from entrovamp.thermo import SegmentedSpectrum, vacf_vdos, vacf_vdos_stream

REPO = Path(__file__).resolve().parents[2]
TINY_DUMP = REPO / "data" / "tiny" / "hcp-AgI-400K-slice.dump"
TYPE_MAP = {1: 47, 2: 53}
MASSES = {47: 107.8682, 53: 126.90447}


def _frames(path):
    parts = Path(path).read_text().split("ITEM: TIMESTEP\n")
    return ["ITEM: TIMESTEP\n" + p for p in parts[1:]]


@pytest.fixture(scope="module")
def tiny():
    from entrovamp.data import parse_lammps_dump
    return parse_lammps_dump(TINY_DUMP, TYPE_MAP, need_velocities=True)


def _mass_vector(z):
    return np.array([MASSES[int(x)] for x in z])


# --- the frame stream ------------------------------------------------------------------

def test_the_stream_yields_the_parsers_frames(tiny):
    from entrovamp.data import LammpsFrameStream

    stream = LammpsFrameStream([TINY_DUMP], TYPE_MAP, need_positions=True)
    steps, vel, pos = zip(*stream)
    np.testing.assert_array_equal(np.array(steps), tiny["timesteps"])
    np.testing.assert_array_equal(np.stack(vel), tiny["velocities"])
    np.testing.assert_array_equal(np.stack(pos), tiny["positions"])
    np.testing.assert_array_equal(stream.atomic_numbers, tiny["atomic_numbers"])
    assert stream.n_frames == 182 and stream.n_dropped == 0
    assert stream.steps_per_frame == 10


@pytest.mark.parametrize("read_bytes", [7, 1000, 40_000])
def test_reads_cut_anywhere_give_the_same_frames_and_count(tiny, monkeypatch,
                                                         read_bytes):
    """The stream reads the file in pieces; a piece boundary inside a header, a step
    line or an atom line must change nothing."""
    import entrovamp.data.chunks as chunks
    from entrovamp.data import LammpsFrameStream, count_lammps_frames

    monkeypatch.setattr(chunks, "_READ_BYTES", read_bytes)
    if read_bytes > 100:
        steps, vel = zip(*LammpsFrameStream(TINY_DUMP, TYPE_MAP))
        np.testing.assert_array_equal(np.array(steps), tiny["timesteps"])
        np.testing.assert_array_equal(np.stack(vel), tiny["velocities"])
    assert count_lammps_frames(TINY_DUMP) == 182
    assert chunks._count_headers(TINY_DUMP) == (182, 0, 1810)


def test_velocities_only_by_default(tiny):
    from entrovamp.data import LammpsFrameStream

    first = next(iter(LammpsFrameStream(TINY_DUMP, TYPE_MAP)))
    assert len(first) == 2 and first[1].shape == (432, 3)


def test_the_stream_over_chunks_is_the_join(tmp_path, tiny):
    from entrovamp.data import LammpsFrameStream, parse_lammps_chunks

    frames = _frames(TINY_DUMP)
    (tmp_path / "c1.dump").write_text("".join(frames[:100]))
    (tmp_path / "c2.dump").write_text("".join(frames[99:]))     # step 990 twice
    paths = [tmp_path / "c1.dump", tmp_path / "c2.dump"]
    stream = LammpsFrameStream(paths, TYPE_MAP)
    steps, vel = zip(*stream)
    joined = parse_lammps_chunks(paths, TYPE_MAP, need_velocities=True)
    np.testing.assert_array_equal(np.array(steps), joined["timesteps"])
    np.testing.assert_array_equal(np.stack(vel), joined["velocities"])
    np.testing.assert_array_equal(np.stack(vel), tiny["velocities"])
    assert stream.n_dropped == 1 == joined["n_dropped"]
    assert stream.n_dropped_at_joins == 1 == joined["n_dropped_at_joins"]
    assert stream.chunk_frames == [100, 82]


def test_max_frames_caps_the_stream():
    from entrovamp.data import LammpsFrameStream

    stream = LammpsFrameStream(TINY_DUMP, TYPE_MAP, max_frames=50)
    assert len(list(stream)) == 50 and stream.n_frames == 50


def _synthetic(path, steps, n_atoms=4, types=None):
    types = types or [1] * n_atoms
    lines = []
    for s in steps:
        lines += ["ITEM: TIMESTEP", str(s), "ITEM: NUMBER OF ATOMS", str(n_atoms),
                  "ITEM: BOX BOUNDS pp pp pp", "0 10", "0 10", "0 10",
                  "ITEM: ATOMS id type xu yu zu vx vy vz"]
        lines += [f"{a + 1} {types[a]} {a}.0 0.0 0.0 0.1 0.2 0.3" for a in range(n_atoms)]
    path.write_text("\n".join(lines) + "\n")
    return path


@pytest.mark.parametrize("second,match", [
    (dict(steps=range(50, 100, 10), n_atoms=5), "atom"),
    (dict(steps=range(50, 100, 10), types=[1, 1, 2, 2]), "species"),
    (dict(steps=range(50, 150, 20)), "spacing"),
    (dict(steps=range(70, 120, 10)), "gap"),
])
def test_the_stream_refuses_what_the_join_refuses(tmp_path, second, match):
    from entrovamp.data import LammpsFrameStream

    a = _synthetic(tmp_path / "a.dump", range(0, 50, 10))
    b = _synthetic(tmp_path / "b.dump", **second)
    with pytest.raises(ValueError, match=match):
        list(LammpsFrameStream([a, b], {1: 13, 2: 29}))


def test_the_frame_count_is_exact_without_parsing(tmp_path):
    from entrovamp.data import count_lammps_frames

    assert count_lammps_frames([TINY_DUMP]) == 182
    frames = _frames(TINY_DUMP)
    (tmp_path / "c1.dump").write_text("".join(frames[:100]))
    (tmp_path / "c2.dump").write_text("".join(frames[99:]))
    (tmp_path / "d2.dump").write_text("".join(frames[100:]))
    assert count_lammps_frames([tmp_path / "c1.dump", tmp_path / "c2.dump"]) == 182
    assert count_lammps_frames([tmp_path / "c1.dump", tmp_path / "d2.dump"]) == 182
    assert count_lammps_frames([TINY_DUMP], max_frames=40) == 40


# --- the accumulator -------------------------------------------------------------------

@pytest.mark.parametrize("seg", [16, 64, 91, 182])
@pytest.mark.parametrize("window,remove_com", [("hann", True), ("none", False)])
def test_the_accumulator_is_vacf_vdos_on_the_tiny_dump(tiny, seg, window, remove_com):
    vel = tiny["velocities"]
    m = _mass_vector(tiny["atomic_numbers"])
    E0, g0 = vacf_vdos(vel, dt_fs=10, masses=m, window=window, remove_com=remove_com,
                       segment_frames=seg)
    acc = SegmentedSpectrum(seg, dt_fs=10, masses=m, window=window,
                            remove_com=remove_com)
    for v in vel:
        acc.push(v)
    E1, g1 = acc.result()
    assert acc.n_segments == 182 // seg and acc.n_frames == 182
    assert acc.n_frames_dropped == 182 % seg            # the trailing remainder
    np.testing.assert_array_equal(E1, E0)
    # 1e-12 relative to the spectrum: numpy's sum over atoms (the centre of mass)
    # rounds differently with the array's memory alignment, which moves the last
    # digit of the tail bins (measured: 6e-22 absolute on a 265-per-eV peak).
    np.testing.assert_allclose(g1, g0, rtol=1e-12, atol=1e-12 * g0.max())


def test_the_accumulator_is_vacf_vdos_on_random_data():
    rng = np.random.default_rng(7)
    vel = rng.standard_normal((1000, 9, 3)).astype(np.float32)
    m = rng.uniform(1, 200, 9)
    E0, g0 = vacf_vdos(vel, dt_fs=2.5, masses=m, segment_frames=128)
    E1, g1 = vacf_vdos_stream(iter(vel), dt_fs=2.5, masses=m, segment_frames=128)
    np.testing.assert_array_equal(E1, E0)
    np.testing.assert_allclose(g1, g0, rtol=1e-12, atol=1e-12 * g0.max())


def test_the_accumulator_refuses_what_vacf_vdos_refuses():
    vel = np.ones((10, 2, 3)) + np.arange(10)[:, None, None]
    with pytest.raises(ValueError, match="segment_frames"):
        vacf_vdos(vel, dt_fs=1, segment_frames=11)
    acc = SegmentedSpectrum(11, dt_fs=1)
    for v in vel:
        acc.push(v)
    with pytest.raises(ValueError, match="segment_frames"):
        acc.result()
    with pytest.raises(ValueError, match="segment_frames"):
        SegmentedSpectrum(1, dt_fs=1)


# --- the driver ------------------------------------------------------------------------

def _cfg(**over):
    cfg = {"traj_file": str(TINY_DUMP), "dt_fs": 10, "T_K": 400, "type_map": TYPE_MAP,
           "kind": "quantum", "quadrature": "trapezoid", "low_e_cut_eV": 1e-12}
    cfg.update(over)
    return cfg


def _expected(vel, z, lo, seg, kind="quantum"):
    from entrovamp.thermo import s_vib
    E, g = vacf_vdos(vel[lo:], dt_fs=10, masses=_mass_vector(z), segment_frames=seg)
    return E, g, s_vib(E, g, T=400.0, low_e_cut=1e-12, kind=kind)["S_J_per_mol_K_of_dos"]


@pytest.mark.parametrize("window", [{}, {"skip_frames": 20}, {"start_frac": 0.25}])
def test_the_driver_streams_when_segment_frames_is_set(tiny, window, monkeypatch):
    """Same numbers as loading the window and calling vacf_vdos, and the record is
    never loaded: the whole-file parser is not called."""
    import entrovamp.data as data
    import entrovamp.data.chunks as chunks

    lo = {"skip_frames": 20, "start_frac": int(0.25 * 182)}.get(
        next(iter(window), None), 0)
    E, g, want = _expected(tiny["velocities"], tiny["atomic_numbers"], lo, 32)

    def refuse(*a, **k):
        raise AssertionError("the streamed path loaded the whole record")
    monkeypatch.setattr(chunks, "parse_lammps_dump", refuse)
    monkeypatch.setattr(data, "parse_lammps_dump", refuse)
    r = run_svib(_cfg(segment_frames=32, **window))
    assert r["streamed"] is True
    assert r["S_J_per_mol_K_of_dos"] == pytest.approx(want, rel=1e-12)
    assert r["frame_window"] == [lo, 182] and r["n_frames"] == 182
    assert r["n_frames_used"] == 182 - lo and r["n_segments"] == (182 - lo) // 32
    assert r["dE_eV"] == pytest.approx(float(E[1] - E[0]), rel=1e-12)
    assert r["g_at_E0_modes_per_atom_per_eV"] == pytest.approx(float(g[0]), rel=1e-12)
    assert r["n_frames_dropped_at_joins"] == 0 and r["steps_per_frame"] == 10


def test_the_streamed_report_has_the_loaded_reports_fields_plus_streamed(tiny,
                                                                        monkeypatch):
    """Every field of the loaded path, same meaning; `streamed` is the one addition.
    The loaded path is still there behind a module switch, for exactly this check."""
    import entrovamp.svib as svib

    streamed = run_svib(_cfg(segment_frames=32, skip_frames=4))
    monkeypatch.setattr(svib, "STREAM_SEGMENTS", False)
    loaded = run_svib(_cfg(segment_frames=32, skip_frames=4))
    assert set(streamed) - set(loaded) == {"streamed"}
    assert "streamed" not in run_svib(_cfg())                  # one window: loaded
    for key, value in loaded.items():
        if isinstance(value, float) or key in ("classical", "quantum", "zpe"):
            assert streamed[key] == pytest.approx(value, rel=1e-12), key
        else:
            assert streamed[key] == value, key


def test_a_streamed_window_outside_the_record_is_refused():
    for bad in ({"skip_frames": 182}, {"start_frac": 1.0}):
        with pytest.raises((SystemExit, ValueError)):
            run_svib(_cfg(segment_frames=32, **bad))
    with pytest.raises(ValueError, match="segment_frames"):
        run_svib(_cfg(segment_frames=200))


def test_the_streamed_chunks_count_the_repeated_frame(tmp_path, tiny):
    frames = _frames(TINY_DUMP)
    (tmp_path / "c1.dump").write_text("".join(frames[:100]))
    (tmp_path / "c2.dump").write_text("".join(frames[99:]))
    r = run_svib(_cfg(traj_file=[str(tmp_path / "c1.dump"), str(tmp_path / "c2.dump")],
                      segment_frames=32, start_frac=0.1))
    _, _, want = _expected(tiny["velocities"], tiny["atomic_numbers"], 18, 32)
    assert r["streamed"] and r["n_frames_dropped_at_joins"] == 1 and r["n_chunks"] == 2
    assert r["S_J_per_mol_K_of_dos"] == pytest.approx(want, rel=1e-12)


def test_svib_from_trajectory_streams_with_segment_frames(tiny):
    r = svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map=TYPE_MAP,
                             segment_frames=64)
    assert r["streamed"] is True and r["n_segments"] == 2
    one = svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map=TYPE_MAP)
    assert "streamed" not in one


def test_the_one_window_loader_reads_no_positions(monkeypatch):
    """svib needs velocities only, so the one-window path does not keep positions."""
    import entrovamp.data.chunks as chunks

    seen = {}
    real = chunks.parse_lammps_dump

    def spy(*a, **k):
        seen.update(k)
        return real(*a, **k)
    monkeypatch.setattr(chunks, "parse_lammps_dump", spy)
    run_svib(_cfg())
    assert seen.get("need_positions") is False and seen.get("need_velocities") is True


# --- one de-duplication rule everywhere ------------------------------------------------
# The reference reader drops every frame whose step is <= the last step it kept, in a
# file and across files, and counts them; so do all three readers here (RecordFilter).
# Anything beyond a single restart frame at a chunk join is warned about. A gap among the
# kept frames is still refused: it corrupts the spectrum and the reference reader does not see it.

_DROP_WARNING = "dropped"


def _svib_both(paths, caplog, **cfg):
    """The S_vib report of `paths`, loaded and streamed, and the warnings each logged."""
    import logging

    import entrovamp.svib as svib
    out = {}
    for streamed in (False, True):
        caplog.clear()
        old = svib.STREAM_SEGMENTS
        svib.STREAM_SEGMENTS = streamed
        try:
            with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
                r = run_svib(_cfg(traj_file=[str(p) for p in paths], segment_frames=32,
                                  **cfg))
        finally:
            svib.STREAM_SEGMENTS = old
        # the record's bookkeeping warnings; not the one every 32-frame segment gets for
        # its resolution (tests/unit/test_svib_driver.py)
        out[streamed] = (r, [rec.getMessage() for rec in caplog.records
                             if rec.levelno >= logging.WARNING
                             and "S_vib is not converged at this length"
                             not in rec.getMessage()])
    return out


def _clean(**cfg):
    return run_svib(_cfg(segment_frames=32, **cfg))


def _same_spectrum(r, clean):
    for key in ("S_J_per_mol_K_of_dos", "dE_eV", "n_frames", "n_segments"):
        assert r[key] == pytest.approx(clean[key], rel=1e-12), key


def test_a_restart_frame_written_twice_inside_one_file_is_dropped_and_warned(tmp_path,
                                                                             caplog):
    """`dump_modify append` after `read_restart` writes the restart step's frame twice
    in one file: the frame just kept, repeated with the same step. That is the benign
    repeat a chunk join also has, so it is dropped, counted and warned about, not
    refused; a step going BACKWARDS inside a file still is."""
    frames = _frames(TINY_DUMP)
    path = tmp_path / "dup.dump"
    path.write_text("".join(frames[:100] + [frames[99]] + frames[100:]))   # 183 frames
    clean = _clean()
    for streamed, (r, warned) in _svib_both([path], caplog).items():
        _same_spectrum(r, clean)
        assert r["n_frames_dropped_duplicate"] == 1, streamed
        assert r["n_frames_dropped_at_joins"] == 0, streamed
        assert "n_frames_dropped_out_of_order" not in r, streamed
        assert any(_DROP_WARNING in w and "dup.dump step 990" in w for w in warned), warned
    joined, stream, steps, counted = _read_all_three([path])
    assert counted == len(steps) == len(joined["timesteps"]) == 182
    for got in (joined, stream.rule.bookkeeping()):
        assert got["n_out_of_order"] == 0 and got["dropped_unexpected"] == [
            (str(path), 990)]


def test_a_restart_repeat_needs_the_frame_just_kept(tmp_path):
    """Only the IMMEDIATE repeat of the last kept step is a restart repeat: the same
    step again after a backwards one is out of order like it."""
    frames = _frames(TINY_DUMP)
    path = tmp_path / "back_then_same.dump"
    path.write_text("".join(frames[:100] + [frames[50], frames[99]] + frames[100:]))
    _refused_by_all_three([path], r"step 500 follows the kept step 990; 2 frame\(s\)")


def test_a_two_frame_overlap_at_a_join_is_dropped_and_warned(tmp_path, caplog):
    frames = _frames(TINY_DUMP)
    (tmp_path / "c1.dump").write_text("".join(frames[:100]))
    (tmp_path / "c2.dump").write_text("".join(frames[98:]))     # steps 980, 990 again
    clean = _clean()
    paths = [tmp_path / "c1.dump", tmp_path / "c2.dump"]
    for streamed, (r, warned) in _svib_both(paths, caplog).items():
        _same_spectrum(r, clean)
        assert r["n_frames_dropped_duplicate"] == 2 == r["n_frames_dropped_at_joins"]
        assert any("2 frame(s)" in w for w in warned), (streamed, warned)


def test_a_single_restart_frame_at_a_join_is_dropped_without_a_warning(tmp_path, caplog):
    frames = _frames(TINY_DUMP)
    (tmp_path / "c1.dump").write_text("".join(frames[:100]))
    (tmp_path / "c2.dump").write_text("".join(frames[99:]))
    paths = [tmp_path / "c1.dump", tmp_path / "c2.dump"]
    for streamed, (r, warned) in _svib_both(paths, caplog).items():
        assert r["n_frames_dropped_duplicate"] == 1, streamed
        assert not warned, (streamed, warned)


def test_a_backwards_step_inside_a_file_is_refused_unless_accepted(tmp_path, caplog):
    frames = _frames(TINY_DUMP)
    path = tmp_path / "back.dump"
    path.write_text("".join(frames[:120] + [frames[50]] + frames[120:]))   # step 500
    for streamed in (False, True):
        import entrovamp.svib as svib
        old = svib.STREAM_SEGMENTS
        svib.STREAM_SEGMENTS = streamed
        try:
            with pytest.raises(ValueError, match=r"back\.dump: step 500 follows the kept "
                                                 r"step 1190"):
                run_svib(_cfg(traj_file=str(path), segment_frames=32))
        finally:
            svib.STREAM_SEGMENTS = old
    clean = _clean()
    for streamed, (r, warned) in _svib_both(
            [path], caplog, accept_out_of_order_frames=True).items():
        _same_spectrum(r, clean)
        assert r["n_frames_dropped_duplicate"] == 1, streamed
        assert any("back.dump step 500" in w for w in warned), (streamed, warned)


def test_a_gap_is_refused_naming_the_file_and_steps(tmp_path):
    import entrovamp.svib as svib
    from entrovamp.data import count_lammps_frames

    frames = _frames(TINY_DUMP)
    path = tmp_path / "gap.dump"
    path.write_text("".join(frames[:100] + frames[101:]))       # step 1000 missing
    for streamed in (False, True):
        old = svib.STREAM_SEGMENTS
        svib.STREAM_SEGMENTS = streamed
        try:
            with pytest.raises(ValueError, match=r"gap.*gap\.dump.*step 1010.*990"):
                run_svib(_cfg(traj_file=str(path), segment_frames=32))
        finally:
            svib.STREAM_SEGMENTS = old
    with pytest.raises(ValueError, match="gap"):
        count_lammps_frames(path)


def test_the_header_count_applies_the_same_rule(tmp_path):
    from entrovamp.data import count_lammps_frames

    frames = _frames(TINY_DUMP)
    (tmp_path / "dup.dump").write_text("".join(frames[:100] + [frames[99]] + frames[100:]))
    (tmp_path / "c2.dump").write_text("".join(frames[98:]))
    (tmp_path / "c1.dump").write_text("".join(frames[:100]))
    assert count_lammps_frames(tmp_path / "dup.dump") == 182      # a restart repeat
    assert count_lammps_frames([tmp_path / "c1.dump", tmp_path / "c2.dump"]) == 182
    (tmp_path / "back.dump").write_text("".join(frames[:120] + [frames[50]] + frames[120:]))
    with pytest.raises(ValueError, match="accept_out_of_order"):
        count_lammps_frames(tmp_path / "back.dump")
    assert count_lammps_frames(tmp_path / "back.dump", accept_out_of_order=True) == 182


def test_the_header_count_stops_judging_at_the_cap_as_the_stream_does(tmp_path):
    """With max_frames the stream never reads past the cap, so it never refuses what
    lies there; the header count must not be stricter."""
    from entrovamp.data import LammpsFrameStream, count_lammps_frames

    frames = _frames(TINY_DUMP)
    path = tmp_path / "late.dump"
    path.write_text("".join(frames[:120] + [frames[50]] + frames[120:]))   # at 120
    assert len(list(LammpsFrameStream(path, TYPE_MAP, max_frames=100))) == 100
    assert count_lammps_frames(path, max_frames=100) == 100
    with pytest.raises(ValueError, match="accept_out_of_order"):
        count_lammps_frames(path, max_frames=150)


def test_a_streamed_window_past_the_end_is_refused_before_the_stream(monkeypatch):
    """skip_frames >= the record's length is caught by the header count, not after
    reading every frame (minutes on a production chain)."""
    import entrovamp.data.chunks as chunks

    def refuse(self):
        raise AssertionError("the stream was read before the window was checked")
        yield
    monkeypatch.setattr(chunks.LammpsFrameStream, "__iter__", refuse)
    with pytest.raises(SystemExit, match="skip_frames"):
        run_svib(_cfg(segment_frames=32, skip_frames=182))


# --- a drop that is not the overlap at a chunk join is refused ------------------------
# Dropping every frame whose step is not after the last kept one is right for the
# overlap at a chunk join (the restart frame, or a tail of the previous chunk written
# again). A step counter that restarts mid-record -- a second run appended to a dump,
# or a chunk that starts its counter at 0 again -- is dropped by the same rule, and the
# record is then two runs spliced together, or one run short, with a spectrum that
# still looks like one. So the three readers refuse every drop that is not that
# overlap, naming the file, the two steps and the count, unless asked to accept it.

def _read_all_three(paths, **kw):
    """The record of `paths` by each reader: (joined, stream, steps, header count)."""
    from entrovamp.data import LammpsFrameStream, count_lammps_frames, parse_lammps_chunks

    joined = parse_lammps_chunks(paths, TYPE_MAP, need_velocities=True, **kw)
    stream = LammpsFrameStream(paths, TYPE_MAP, **kw)
    steps = [s for s, _v in stream]
    return joined, stream, steps, count_lammps_frames(paths, **kw)


def _refused_by_all_three(paths, match):
    from entrovamp.data import LammpsFrameStream, count_lammps_frames, parse_lammps_chunks

    with pytest.raises(ValueError, match=match):
        parse_lammps_chunks(paths, TYPE_MAP)
    with pytest.raises(ValueError, match=match):
        list(LammpsFrameStream(paths, TYPE_MAP))
    with pytest.raises(ValueError, match=match):
        count_lammps_frames(paths)


def test_a_counter_that_restarts_inside_a_file_is_refused_by_every_reader(tmp_path):
    frames = _frames(TINY_DUMP)
    path = tmp_path / "appended.dump"
    path.write_text("".join(frames[:120] + frames))       # 0..1190, then 0..1810 again
    _refused_by_all_three([path], r"appended\.dump: step 0 follows the kept step 1190; "
                                  r"120 frame\(s\) of this file.*accept_out_of_order")
    joined, stream, steps, counted = _read_all_three([path], accept_out_of_order=True)
    assert counted == len(steps) == len(joined["timesteps"]) == 182
    for got in (joined, stream.rule.bookkeeping()):
        assert got["n_out_of_order"] == 120 and got["n_dropped"] == 120
        assert got["n_dropped_at_joins"] == 0


def test_a_chunk_whose_counter_restarts_at_zero_is_refused(tmp_path):
    """c2 restarts its counter at 0 and runs longer than c1: its first 100 frames are
    not after c1's last step, and the old rule took them for a 100-frame overlap. An
    overlap repeats frames AFTER the previous chunk's first one; these do not."""
    frames = _frames(TINY_DUMP)
    (tmp_path / "c1.dump").write_text("".join(frames[:100]))      # 0..990
    (tmp_path / "c2.dump").write_text("".join(frames))            # 0..1810
    paths = [tmp_path / "c1.dump", tmp_path / "c2.dump"]
    _refused_by_all_three(paths, r"c2\.dump: step 0 follows the kept step 990; 100 "
                                 r"frame\(s\)")
    joined, _stream, _steps, counted = _read_all_three(paths, accept_out_of_order=True)
    assert counted == 182 and joined["n_out_of_order"] == 100


def test_a_chunk_that_contributes_no_frame_is_refused(tmp_path):
    """c2 restarted at 0 and is shorter than c1: every frame of it is dropped."""
    frames = _frames(TINY_DUMP)
    (tmp_path / "c1.dump").write_text("".join(frames))            # 0..1810
    (tmp_path / "c2.dump").write_text("".join(frames[:50]))       # 0..490
    paths = [tmp_path / "c1.dump", tmp_path / "c2.dump"]
    _refused_by_all_three(paths, r"c2\.dump contributes no frame: its 50 frame\(s\), "
                                 r"steps 0 to 490, are not after the kept step 1810")
    joined, _stream, _steps, counted = _read_all_three(paths, accept_out_of_order=True)
    assert counted == 182 and joined["n_out_of_order"] == 50
    assert joined["chunk_frames"] == [182, 0]


def test_the_overlap_at_a_join_is_still_dropped_without_an_error(tmp_path):
    frames = _frames(TINY_DUMP)
    (tmp_path / "c1.dump").write_text("".join(frames[:100]))      # 0..990
    (tmp_path / "c2.dump").write_text("".join(frames[90:]))       # 900..1810
    joined, stream, steps, counted = _read_all_three(
        [tmp_path / "c1.dump", tmp_path / "c2.dump"])
    assert counted == len(steps) == 182
    for got in (joined, stream.rule.bookkeeping()):
        assert got["n_dropped"] == 10 == got["n_dropped_at_joins"]
        assert got["n_out_of_order"] == 0 and got["n_dropped_unexpected"] == 10


def test_the_lists_of_dropped_frames_are_bounded_and_counted(tmp_path):
    from entrovamp.data.chunks import MAX_LISTED

    frames = _frames(TINY_DUMP)
    path = tmp_path / "appended.dump"
    path.write_text("".join(frames[:120] + frames))
    joined = _read_all_three([path], accept_out_of_order=True)[0]
    assert len(joined["dropped_unexpected"]) == MAX_LISTED < 120
    assert len(joined["out_of_order"]) == MAX_LISTED
    assert joined["n_dropped_unexpected"] == 120 == joined["n_out_of_order"]
    assert joined["out_of_order"][0] == (str(path), 1190, 0)


def test_the_svib_report_records_an_accepted_out_of_order_drop(tmp_path, caplog):
    from entrovamp.data.chunks import MAX_LISTED

    frames = _frames(TINY_DUMP)
    path = tmp_path / "appended.dump"
    path.write_text("".join(frames[:120] + frames))
    for streamed, (r, warned) in _svib_both(
            [path], caplog, accept_out_of_order_frames=True).items():
        assert r["accept_out_of_order_frames"] is True, streamed
        assert r["n_frames_dropped_out_of_order"] == 120, streamed
        assert r["dropped_out_of_order"][0] == {"file": "appended.dump",
                                                "after_step": 1190, "step": 0}
        assert len(r["dropped_out_of_order"]) == MAX_LISTED
        assert any("120 frame(s)" in w and "accept_out_of_order_frames" in w
                   for w in warned), (streamed, warned)
    plain = _clean()
    for key in ("accept_out_of_order_frames", "n_frames_dropped_out_of_order",
                "dropped_out_of_order"):
        assert key not in plain, key       # a report without the opt-in is unchanged


def test_a_refusal_through_the_config_cli_is_a_clean_exit_naming_svibs_key(tmp_path):
    """One file, config mode: the reader's refusal reaches the user as
    `entrovamp svib: ...`, with the key and flag svib takes -- not a traceback, and
    not the reader's argument name alone."""
    import yaml

    from entrovamp.cli import main

    frames = _frames(TINY_DUMP)
    path = tmp_path / "back.dump"
    path.write_text("".join(frames[:120] + [frames[50]] + frames[120:]))
    cfg = tmp_path / "svib.yaml"
    cfg.write_text(yaml.safe_dump(_cfg(traj_file=str(path))))
    with pytest.raises(SystemExit) as exc:
        main(["svib", "-c", str(cfg)])
    msg = str(exc.value.code)
    assert msg.startswith("entrovamp svib: ") and "back.dump: step 500" in msg, msg
    assert "accept_out_of_order_frames: true" in msg
    assert "--accept-out-of-order-frames" in msg


def test_the_opt_in_must_be_a_boolean():
    with pytest.raises(SystemExit, match="accept_out_of_order_frames"):
        run_svib(_cfg(accept_out_of_order_frames="yes"))


def test_the_trajectory_mode_takes_the_opt_in(tmp_path, capsys):
    import json

    from entrovamp.cli import main

    frames = _frames(TINY_DUMP)
    path = tmp_path / "appended.dump"
    path.write_text("".join(frames[:120] + frames))
    with pytest.raises(ValueError, match="accept_out_of_order"):
        svib_from_trajectory([path], T=400, dt_fs=10, type_map=TYPE_MAP)
    r = svib_from_trajectory([path], T=400, dt_fs=10, type_map=TYPE_MAP,
                             accept_out_of_order_frames=True)
    assert r["n_frames_dropped_out_of_order"] == 120
    assert r["settings"]["accept_out_of_order_frames"] == {"value": True,
                                                           "source": "stated"}
    capsys.readouterr()
    assert main(["svib", str(path), "-T", "400", "--dt-fs", "10", "--type-map",
                 "1:47,2:53", "--accept-out-of-order-frames"]) == 0
    assert json.loads(capsys.readouterr().out)["n_frames_dropped_out_of_order"] == 120


def test_the_shipped_md_runs_join_without_any_drop():
    """The rule cannot fire on the repository's MD runs, checked on a bare clone from
    the committed manifests. Each Li3PS4 chain is four chunks, one frame every 6 steps
    from step 0, chunk ends at steps 1000000, 2500000, 4000000, 5000000
    (md/li3ps4/README.md; `python md/manifest.py --check --seams li3ps4` on the linked
    files: 225 seams, all consecutive, last step + 6 = next first step); each AgI run
    is one file, steps 0 to 2000000 every 10 (md/agi/results/manifest.yaml). Those
    step sequences give the manifests' n_frames exactly, so no frame repeats, and the
    filter keeps every one of them."""
    import yaml

    from entrovamp.data import RecordFilter

    def kept(files_steps):
        rule = RecordFilter()
        n = 0
        for i, steps in enumerate(files_steps):
            rule.start_file(f"chunk{i}")
            n += sum(rule.keep(s) for s in steps)
            rule.end_file()
        assert rule.n_dropped == 0 and rule.n_out_of_order == 0
        return n

    md = REPO / "md"
    lps = yaml.safe_load((md / "li3ps4" / "results" / "manifest.yaml").read_text())
    ends = [1000000, 2500000, 4000000, 5000000]
    starts = [0] + [e - e % 6 + 6 for e in ends[:-1]]          # 0, 1000002, ...
    n_chain = kept([range(a, b + 1, 6) for a, b in zip(starts, ends)])
    assert len(lps["runs"]) == 75
    for run in lps["runs"]:
        assert len(run["files"]) == 4 and run["timestep_fs"] == 6
        assert run["n_frames"] == n_chain == 833334, run["name"]
    agi = yaml.safe_load((md / "agi" / "results" / "manifest.yaml").read_text())
    n_agi = kept([range(0, 2000001, 10)])
    for run in agi["runs"]:
        if run["name"].endswith("_400K"):
            assert len(run["files"]) == 1 and run["n_frames"] == n_agi == 200001
        else:
            # 380 K and biased runs: one file each, so no seam for the rule to act on;
            # their step grid against n_frames is checked on the linked files by
            # `python md/manifest.py --check agi` (tests/md/test_md_agi_es.py).
            assert len(run["files"]) == 1, run["name"]


# --- max_frames over several files: one budget, as the stream spends it -----------------
# parse_lammps_chunks used to pass max_frames to EVERY file: a first chunk longer than the
# cap was cut, the next chunk then read as a gap (a false refusal), and with an overlap at
# the join the frame at the cap could be the later chunk's re-written copy.

def _seam_cases(tmp_path):
    frames = _frames(TINY_DUMP)                          # steps 0, 10, ..., 1810
    two = tmp_path / "two"
    two.mkdir()
    (two / "c1.dump").write_text("".join(frames[:10]))                # 0..90
    (two / "c2.dump").write_text("".join(frames[9:20]))               # 90 again, ..190
    three = tmp_path / "three"
    three.mkdir()
    (three / "c1.dump").write_text("".join(frames[:5] + [frames[4]] + frames[5:8]))
    (three / "c2.dump").write_text("".join(frames[5:14]))             # 3-frame overlap
    (three / "c3.dump").write_text("".join(frames[13:20]))            # restart frame
    return {"restart repeat at the join": (sorted(two.glob("*.dump")), 10),
            "repeat inside, overlap at the join": (sorted(three.glob("*.dump")), 8)}


@pytest.mark.parametrize("case", ["restart repeat at the join",
                                  "repeat inside, overlap at the join"])
def test_capped_chunks_equal_the_capped_stream_across_a_seam(tmp_path, case):
    """For every cap -- below, at and above the first chunk's length, and past the end
    -- the joined record is the stream's: same frames, same bytes, same counts."""
    from entrovamp.data import LammpsFrameStream, count_lammps_frames, parse_lammps_chunks

    paths, first_len = _seam_cases(tmp_path)[case]
    full = parse_lammps_chunks(paths, TYPE_MAP, need_velocities=True)
    n = len(full["timesteps"])
    assert np.all(np.diff(full["timesteps"]) == 10) and n == 20
    caps = sorted(set(range(1, n + 3)) | {first_len - 1, first_len, first_len + 1})
    for cap in caps:
        joined = parse_lammps_chunks(paths, TYPE_MAP, max_frames=cap,
                                     need_velocities=True)
        stream = LammpsFrameStream(paths, TYPE_MAP, need_positions=True, max_frames=cap)
        got = list(stream)
        want = min(cap, n)
        assert count_lammps_frames(paths, max_frames=cap) == want, cap
        assert len(got) == len(joined["timesteps"]) == want, cap
        assert joined["timesteps"].tolist() == [s for s, _v, _p in got], cap
        assert np.array_equal(joined["velocities"], np.stack([v for _s, v, _p in got]))
        assert np.array_equal(joined["positions"], np.stack([p for _s, _v, p in got]))
        # the frames are the uncapped record's head, byte for byte
        for key in ("timesteps", "positions", "velocities", "cells"):
            assert np.array_equal(joined[key], full[key][:want]), (cap, key)
        assert joined["steps_per_frame"] == (10 if want > 1 else None), cap
        mine = {k: joined[k] for k in stream.rule.bookkeeping()}
        assert mine == stream.rule.bookkeeping(), cap
        assert sum(joined["chunk_frames"]) == want
        assert len(joined["chunk_frames"]) == len(paths)
        assert joined["chunk_frames"][:len(stream.chunk_frames)] == stream.chunk_frames


def test_capped_chunks_never_read_a_file_past_the_cap(tmp_path, monkeypatch):
    """A file past the cap is not parsed (the stream never reaches it either)."""
    import entrovamp.data.chunks as chunks

    paths, first_len = _seam_cases(tmp_path)["restart repeat at the join"]
    opened = []
    real = chunks.parse_lammps_dump
    monkeypatch.setattr(chunks, "parse_lammps_dump",
                        lambda p, *a, **k: opened.append(p) or real(p, *a, **k))
    out = chunks.parse_lammps_chunks(paths, TYPE_MAP, max_frames=first_len)
    assert opened == [paths[0]] and out["chunk_frames"] == [first_len, 0]
