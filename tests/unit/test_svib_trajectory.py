"""S_vib straight from an MD trajectory: ``entrovamp svib TRAJ ... -T --dt-fs``.

The config-free mode is a second door into the SAME driver, so the central test is
an equality: the bundled 182-frame AgI slice through the config-free door and through
a config that states the same settings gives the same report, value for value. The
rest is what the config-free door adds -- defaults a newcomer gets (classical, exact
quadrature from E = 0, standard atomic weights) and a report that says which settings
were stated and which defaulted, refusals that say what is missing, chunk joining, and
a summary a person can read.

The joining of chunk files is `entrovamp.data.parse_lammps_chunks`, tested here too
because the config path's list `traj_file` uses the same function.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import yaml

from entrovamp.svib import run_svib, svib_from_trajectory

REPO = Path(__file__).resolve().parents[2]
TINY_DUMP = REPO / "data" / "tiny" / "hcp-AgI-400K-slice.dump"
TYPE_MAP = {1: 47, 2: 53}                       # the slice's: type 1 is Ag
ASE_MASSES = {"Ag": 107.8682, "I": 126.90447}   # ase.data.atomic_masses[47], [53]


def _frames(path: Path) -> list[str]:
    """The dump split into its frame blocks, each starting at ITEM: TIMESTEP."""
    text = path.read_text()
    parts = text.split("ITEM: TIMESTEP\n")
    assert parts[0] == ""
    return ["ITEM: TIMESTEP\n" + p for p in parts[1:]]


@pytest.fixture(scope="module")
def tiny_frames():
    frames = _frames(TINY_DUMP)
    assert len(frames) == 182
    return frames


@pytest.fixture(scope="module")
def config_free():
    return svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map=TYPE_MAP)


# --- the equality: config-free == config path, same settings --------------------------

def test_config_free_equals_the_config_path_value_for_value(config_free):
    cfg = {"traj_file": str(TINY_DUMP), "dt_fs": 10, "T_K": 400, "type_map": TYPE_MAP,
           "mass_amu": dict(ASE_MASSES), "kind": "classical", "quadrature": "exact",
           "low_e_cut_eV": 0, "window": "hann", "remove_com": True}
    via_config = run_svib(cfg)
    differ = {"traj_file", "selected_by", "masses"}   # bookkeeping of where from
    for key, value in via_config.items():
        if key in differ:
            continue
        assert config_free[key] == value, key
    # the config-free extras are additions, not replacements
    assert set(config_free) - set(via_config) == {"settings"}
    assert config_free["traj_file"] == [str(TINY_DUMP)]
    # and the numbers are numbers: both kinds, quantum above classical
    assert np.isfinite(config_free["S_J_per_mol_K_of_dos"])
    assert config_free["quantum"]["S_J_per_mol_K_of_dos"] > config_free["classical"][
        "S_J_per_mol_K_of_dos"]


def test_the_config_free_defaults_are_the_sound_ones(config_free):
    assert config_free["kind"] == "classical"
    assert config_free["quadrature"] == "exact"
    assert config_free["low_e_cut_eV"] == 0.0
    assert config_free["window"] == "hann" and config_free["remove_com"] is True
    assert config_free["segment_frames"] is None and config_free["n_segments"] == 1
    assert config_free["frame_window"] == [0, 182]
    assert config_free["selected_by"] == {"kind": "default", "quadrature": "default"}


def test_every_setting_is_reported_and_marked_stated_or_default(config_free):
    s = config_free["settings"]
    stated = {"T_K": 400.0, "dt_fs": 10.0, "type_map": {"1": "Ag", "2": "I"}}
    for key, value in stated.items():
        assert s[key] == {"value": value, "source": "stated"}, key
    defaults = {"kind": "classical", "quadrature": "exact", "low_e_cut_eV": 0.0,
                "window": "hann", "remove_com": True, "mass_weighted": True,
                "skip_frames": None, "start_frac": None, "segment_frames": None,
                "on_negative": "error"}
    for key, value in defaults.items():
        assert s[key] == {"value": value, "source": "default"}, key
    assert set(s) == set(stated) | set(defaults)
    json.dumps(config_free)            # the report is plain JSON all the way down


def test_a_stated_setting_is_marked_stated(tmp_path):
    r = svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map={1: "Ag", 2: "I"},
                             kind="quantum", quadrature="trapezoid", low_e_cut_eV=1e-12,
                             skip_frames=20, segment_frames=64)
    s = r["settings"]
    for key, value in (("kind", "quantum"), ("quadrature", "trapezoid"),
                       ("low_e_cut_eV", 1e-12), ("skip_frames", 20),
                       ("segment_frames", 64)):
        assert s[key] == {"value": value, "source": "stated"}, key
    assert r["kind"] == "quantum" and r["selected_by"]["kind"] == "stated"
    assert r["frame_window"] == [20, 182] and r["n_segments"] == 162 // 64
    # symbols and atomic numbers name the same type map
    assert s["type_map"]["value"] == {"1": "Ag", "2": "I"}


# --- masses -----------------------------------------------------------------------

def test_default_masses_are_ases_standard_atomic_weights(config_free):
    from ase.data import atomic_masses

    assert ASE_MASSES == {"Ag": float(atomic_masses[47]), "I": float(atomic_masses[53])}
    for sym, m in ASE_MASSES.items():
        assert config_free["masses"][sym] == {
            "amu": m, "source": "default: ase.data.atomic_masses"}, sym
    assert set(config_free["masses"]) == {"Ag", "I"}


def test_a_stated_mass_overrides_its_species_only():
    r = svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map=TYPE_MAP,
                             masses={"Ag": 108.0})
    assert r["masses"]["Ag"] == {"amu": 108.0, "source": "stated"}
    assert r["masses"]["I"] == {"amu": ASE_MASSES["I"],
                                "source": "default: ase.data.atomic_masses"}
    # and it reaches the spectrum: the masses weight the DOS
    base = svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map=TYPE_MAP)
    assert r["S_J_per_mol_K_of_dos"] != base["S_J_per_mol_K_of_dos"]


def test_the_config_path_mass_amu_is_optional_with_the_same_default():
    cfg = {"traj_file": str(TINY_DUMP), "dt_fs": 10, "T_K": 400, "type_map": TYPE_MAP,
           "kind": "classical", "quadrature": "exact", "low_e_cut_eV": 0}
    defaulted = run_svib(dict(cfg))
    stated = run_svib(dict(cfg, mass_amu=dict(ASE_MASSES)))
    assert defaulted["masses"] == {
        sym: {"amu": m, "source": "default: ase.data.atomic_masses"}
        for sym, m in ASE_MASSES.items()}
    assert stated["masses"] == {sym: {"amu": m, "source": "config"}
                                for sym, m in ASE_MASSES.items()}
    for key in ("S_J_per_mol_K_of_dos", "classical", "quantum", "zpe"):
        assert defaulted[key] == stated[key], key


# --- refusals ---------------------------------------------------------------------

def _main(argv, capsys):
    from entrovamp.cli import main
    with pytest.raises(SystemExit) as exc:
        main(argv)
    captured = capsys.readouterr()
    return exc.value, captured.err + captured.out + (
        exc.value.code if isinstance(exc.value.code, str) else "")


def test_a_missing_temperature_is_refused_and_says_what_it_is(capsys):
    exc, msg = _main(["svib", str(TINY_DUMP), "--dt-fs", "10", "--type-map", "1:Ag,2:I"],
                     capsys)
    assert exc.code != 0
    assert "-T" in msg and "temperature" in msg, msg


def test_a_missing_frame_spacing_is_refused_and_says_what_it_is(capsys):
    exc, msg = _main(["svib", str(TINY_DUMP), "-T", "400", "--type-map", "1:Ag,2:I"],
                     capsys)
    assert exc.code != 0
    flat = " ".join(msg.split())
    assert "--dt-fs" in flat and "SAVED frames" in flat and "dump interval" in flat, msg


def test_a_missing_type_map_is_refused_with_the_types_found_and_the_syntax(capsys):
    exc, msg = _main(["svib", str(TINY_DUMP), "-T", "400", "--dt-fs", "10"], capsys)
    assert exc.code != 0
    flat = " ".join(msg.split())
    assert "[1, 2]" in flat and "--type-map 1:" in flat, msg
    # the API refuses the same way, with the same message
    with pytest.raises(ValueError, match=r"\[1, 2\]"):
        svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10)


def test_a_type_map_missing_a_type_in_the_dump_is_refused():
    with pytest.raises(ValueError, match="type 2"):
        svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map={1: "Ag"})


def test_an_unknown_element_in_the_type_map_is_refused(capsys):
    exc, msg = _main(["svib", str(TINY_DUMP), "-T", "400", "--dt-fs", "10",
                      "--type-map", "1:Ag,2:Xx"], capsys)
    assert exc.code != 0 and "Xx" in msg, msg


def test_a_config_plus_trajectories_is_refused(tmp_path, capsys):
    cfg = tmp_path / "svib.yaml"
    cfg.write_text(yaml.safe_dump({"traj_file": str(TINY_DUMP)}))
    exc, msg = _main(["svib", "-c", str(cfg), str(TINY_DUMP)], capsys)
    assert exc.code != 0
    assert "-c" in msg and "not both" in msg, msg


def test_trajectory_flags_with_a_config_are_refused(tmp_path, capsys):
    """One source of settings: -T beside -c would be a second, silent one."""
    cfg = tmp_path / "svib.yaml"
    cfg.write_text(yaml.safe_dump({"traj_file": str(TINY_DUMP)}))
    exc, msg = _main(["svib", "-c", str(cfg), "-T", "300"], capsys)
    assert exc.code != 0 and "-T" in msg, msg


def test_neither_a_config_nor_a_trajectory_is_refused(capsys):
    exc, msg = _main(["svib", "-T", "400"], capsys)
    assert exc.code != 0 and "TRAJ" in msg, msg


def test_an_extended_xyz_is_refused_with_what_is_supported(tmp_path, capsys):
    xyz = tmp_path / "md.extxyz"
    xyz.write_text("1\n\nAl 0 0 0\n")
    exc, msg = _main(["svib", str(xyz), "-T", "400", "--dt-fs", "10"], capsys)
    assert exc.code != 0 and "LAMMPS" in msg, msg


def test_a_dump_without_velocities_is_refused_with_the_dump_line_to_write(
        tmp_path, tiny_frames, capsys):
    """The refusal says, in one line, what the dump has and the dump line that gives
    S_vib its velocities, and names no argument a command-line user never typed."""
    path = tmp_path / "positions.dump"
    path.write_text("".join(f.replace("xu yu zu vx vy vz", "xu yu zu")
                            for f in tiny_frames[:3]))
    assert "vx" not in path.read_text()
    exc, msg = _main(["svib", str(path), "-T", "400", "--dt-fs", "10", "--type-map",
                      "1:Ag,2:I"], capsys)
    text = exc.code
    assert isinstance(text, str) and "\n" not in text, text
    assert "the dump has no vx vy vz columns (it has: " in text, text
    assert "S_vib needs velocities: write the dump with `id type xu yu zu vx vy vz`" in text
    assert "need_velocities" not in text, text


def test_a_config_given_as_a_positional_is_pointed_at_dash_c(tmp_path, capsys):
    cfg = tmp_path / "svib.yaml"
    cfg.write_text(yaml.safe_dump({"traj_file": str(TINY_DUMP)}))
    exc, msg = _main(["svib", str(cfg)], capsys)
    assert exc.code != 0 and "-c" in msg, msg


# --- chunk joining (entrovamp.data.parse_lammps_chunks) -----------------------------

def _write(path, frames):
    path.write_text("".join(frames))
    return path


def test_two_chunks_with_an_overlapping_frame_give_the_whole_files_spectrum(
        tmp_path, tiny_frames):
    from entrovamp.data import parse_lammps_chunks, parse_lammps_dump
    from entrovamp.thermo import vacf_vdos

    a = _write(tmp_path / "c1.dump", tiny_frames[:100])
    b = _write(tmp_path / "c2.dump", tiny_frames[99:])      # frame 99 in both
    joined = parse_lammps_chunks([a, b], TYPE_MAP, need_velocities=True)
    whole = parse_lammps_dump(TINY_DUMP, TYPE_MAP, need_velocities=True)
    assert joined["n_dropped"] == 1 == joined["n_dropped_at_joins"]
    assert joined["dropped_unexpected"] == []          # the ordinary restart frame
    assert joined["chunk_frames"] == [100, 82]               # frames kept per chunk
    np.testing.assert_array_equal(joined["timesteps"], whole["timesteps"])
    np.testing.assert_array_equal(joined["velocities"], whole["velocities"])
    np.testing.assert_array_equal(joined["positions"], whole["positions"])
    masses = np.where(whole["atomic_numbers"] == 47, ASE_MASSES["Ag"], ASE_MASSES["I"])
    E1, g1 = vacf_vdos(joined["velocities"], dt_fs=10, masses=masses)
    E0, g0 = vacf_vdos(whole["velocities"], dt_fs=10, masses=masses)
    np.testing.assert_allclose(E1, E0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(g1, g0, rtol=0, atol=1e-12)


def test_the_svib_report_of_two_chunks_is_the_whole_files_and_counts_the_drop(
        tmp_path, tiny_frames, config_free):
    a = _write(tmp_path / "c1.dump", tiny_frames[:100])
    b = _write(tmp_path / "c2.dump", tiny_frames[99:])
    r = svib_from_trajectory([a, b], T=400, dt_fs=10, type_map=TYPE_MAP)
    assert r["n_frames_dropped_at_joins"] == 1 == r["n_frames_dropped_duplicate"]
    assert r["n_chunks"] == 2 and r["n_frames"] == 182
    for key in ("S_J_per_mol_K_of_dos", "classical", "quantum", "zpe", "dE_eV",
                "g_at_E0_modes_per_atom_per_eV"):
        assert r[key] == pytest.approx(config_free[key], rel=1e-12, abs=1e-12), key


def test_chunks_without_a_repeated_frame_are_joined_as_they_are(tmp_path, tiny_frames):
    from entrovamp.data import parse_lammps_chunks

    a = _write(tmp_path / "c1.dump", tiny_frames[:90])
    b = _write(tmp_path / "c2.dump", tiny_frames[90:])
    joined = parse_lammps_chunks([a, b], TYPE_MAP)
    assert joined["n_dropped"] == 0 and len(joined["timesteps"]) == 182


def test_one_file_is_exactly_the_parser(tiny_frames):
    from entrovamp.data import parse_lammps_chunks, parse_lammps_dump

    one = parse_lammps_chunks([TINY_DUMP], TYPE_MAP, need_velocities=True)
    ref = parse_lammps_dump(TINY_DUMP, TYPE_MAP, need_velocities=True)
    for key in ref:
        np.testing.assert_array_equal(one[key], ref[key])
    assert one["n_dropped"] == 0 and one["chunk_frames"] == [182]
    assert one["steps_per_frame"] == 10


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
def test_mismatched_chunks_are_refused(tmp_path, second, match):
    from entrovamp.data import parse_lammps_chunks

    a = _synthetic(tmp_path / "a.dump", range(0, 50, 10))       # steps 0..40
    b = _synthetic(tmp_path / "b.dump", **second)
    with pytest.raises(ValueError, match=match):
        parse_lammps_chunks([a, b], {1: 13, 2: 29})


def test_the_config_path_joins_a_list_of_chunks(tmp_path, tiny_frames, monkeypatch):
    """The refusal of a list `traj_file` is gone: the chunks are joined."""
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    _write(tmp_path / "c1.dump", tiny_frames[:100])
    _write(tmp_path / "c2.dump", tiny_frames[99:])
    cfg = {"dt_fs": 10, "T_K": 400, "type_map": TYPE_MAP, "kind": "classical",
           "quadrature": "exact", "low_e_cut_eV": 0}
    chunks = run_svib(dict(cfg, traj_file=["c1.dump", "c2.dump"]))
    whole = run_svib(dict(cfg, traj_file=str(TINY_DUMP)))
    assert chunks["traj_file"] == ["c1.dump", "c2.dump"]
    assert chunks["n_frames_dropped_at_joins"] == 1 and chunks["n_chunks"] == 2
    assert whole["n_frames_dropped_at_joins"] == 0 and whole["n_chunks"] == 1
    for key in ("S_J_per_mol_K_of_dos", "classical", "quantum", "zpe"):
        assert chunks[key] == pytest.approx(whole[key], rel=1e-12, abs=1e-12), key


# --- what is printed ----------------------------------------------------------------

def test_the_summary_prints_both_kinds_and_out_gets_the_json(tmp_path, capsys):
    from entrovamp.cli import main

    out = tmp_path / "svib.json"
    assert main(["svib", str(TINY_DUMP), "-T", "400", "--dt-fs", "10",
                 "--type-map", "1:Ag,2:I", "--out", str(out)]) == 0
    printed = capsys.readouterr().out
    report = json.loads(out.read_text())
    assert "classical" in printed and "quantum" in printed
    assert "J/(K mol" in printed and "k_B" in printed
    for word in ("ZPE", "dE", "g(0)", "frames", "10 fs"):
        assert word in printed, word
    c = report["classical"]["S_J_per_mol_K_of_dos"]
    q = report["quantum"]["S_J_per_mol_K_of_dos"]
    assert f"{c:.3f}" in printed and f"{q:.3f}" in printed
    assert str(out) in printed
    assert report["settings"]["T_K"] == {"value": 400.0, "source": "stated"}
    assert not printed.lstrip().startswith("{"), "a summary, not the JSON"


def test_without_out_a_pipe_gets_the_json(capsys):
    """pytest's captured stdout is not a terminal: the JSON goes to stdout, as before."""
    from entrovamp.cli import main

    assert main(["svib", str(TINY_DUMP), "-T", "400", "--dt-fs", "10",
                 "--type-map", "1:Ag,2:I", "--kind", "quantum"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["kind"] == "quantum" and report["settings"]["kind"]["source"] == "stated"


def test_the_cli_flags_reach_the_function(tmp_path, capsys):
    from entrovamp.cli import main

    assert main(["svib", str(TINY_DUMP), "-T", "400", "--dt-fs", "10",
                 "--type-map", "1:47,2:53", "--mass", "Ag:108.0",
                 "--quadrature", "trapezoid", "--low-e-cut", "1e-12",
                 "--start-frac", "0.25", "--segment-frames", "32"]) == 0
    r = json.loads(capsys.readouterr().out)
    want = svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map=TYPE_MAP,
                                masses={"Ag": 108.0}, quadrature="trapezoid",
                                low_e_cut_eV=1e-12, start_frac=0.25, segment_frames=32)
    assert r["S_J_per_mol_K_of_dos"] == want["S_J_per_mol_K_of_dos"]
    assert r["settings"] == json.loads(json.dumps(want["settings"]))
    assert r["frame_window"] == [45, 182]


def test_the_g0_advice_appears_only_when_g0_is_not_small(config_free):
    from entrovamp.svib import G0_ADVICE_RATIO, format_svib_summary

    r = json.loads(json.dumps(config_free))
    r["g_max_modes_per_atom_per_eV"] = 100.0
    r["g_at_E0_modes_per_atom_per_eV"] = 100.0 * G0_ADVICE_RATIO * 2
    summary = format_svib_summary(r)
    assert "finite g(0): diffusive motion is counted as vibration" in summary
    # the line says what it means instead of sending the reader to a docstring
    assert "2PT" in summary and "harmonic model's answer" in summary
    assert "docstring" not in summary
    r["g_at_E0_modes_per_atom_per_eV"] = 100.0 * G0_ADVICE_RATIO / 2
    assert "diffusive" not in format_svib_summary(r)


def test_the_help_names_the_supported_input(capsys):
    from entrovamp.cli import main

    with pytest.raises(SystemExit):
        main(["svib", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "LAMMPS" in out and "--type-map" in out and "--dt-fs" in out
    assert "(default: classical)" in out
    # what --skip-frames counts, and the time-cut identity, where users look
    assert "index of the first frame kept" in out and "floor(1000" in out


# --- system.yaml, masses, refusals and the printed summary ---------------------------

def _system_yaml(tmp_path, **extra):
    path = tmp_path / "system.yaml"
    path.write_text(yaml.safe_dump({
        "name": "X", "data_root": ".", "timestep_fs": 10, "type_map": {1: 47, 2: 53},
        "phases": {"hcp": {"files": ["t.dump"]}}, **extra}))
    return path


def test_system_gives_the_type_map_and_the_kind_and_checks_dt(tmp_path, capsys):
    from entrovamp.cli import main
    from entrovamp.spec import SystemSpec

    spec = SystemSpec.from_yaml(_system_yaml(tmp_path, svib_kind="quantum"))
    r = svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, spec=spec)
    assert r["settings"]["type_map"] == {"value": {"1": "Ag", "2": "I"},
                                         "source": "system.yaml"}
    assert r["kind"] == "quantum" and r["selected_by"]["kind"] == "system.yaml"
    assert r["settings"]["quadrature"]["source"] == "default"
    # a stated argument still beats system.yaml
    assert svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, spec=spec,
                                kind="classical")["selected_by"]["kind"] == "stated"
    # the timestep cross-check, in the flag's own words
    with pytest.raises(ValueError, match=r"--dt-fs .* timestep_fs = 10"):
        svib_from_trajectory([TINY_DUMP], T=400, dt_fs=6, spec=spec)
    exc, msg = _main(["svib", str(TINY_DUMP), "-T", "400", "--dt-fs", "6", "--system",
                      str(tmp_path / "system.yaml")], capsys)
    assert exc.code != 0 and "--dt-fs" in msg and "config" not in msg, msg
    # and through the command, the type map comes from it
    out = tmp_path / "r.json"
    assert main(["svib", str(TINY_DUMP), "-T", "400", "--dt-fs", "10", "--system",
                 str(tmp_path / "system.yaml"), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["settings"]["type_map"]["source"] == "system.yaml"


def test_a_mass_for_a_species_not_present_is_refused(capsys):
    with pytest.raises(ValueError, match=r"\['Li'\].*\['Ag', 'I'\]"):
        svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map=TYPE_MAP,
                             masses={"Li": 6.94})
    exc, msg = _main(["svib", str(TINY_DUMP), "-T", "400", "--dt-fs", "10",
                      "--type-map", "1:Ag,2:I", "--mass", "Li:6.94"], capsys)
    assert exc.code != 0 and "Li" in msg and "Ag" in msg, msg


def test_the_api_raises_exceptions_not_system_exit():
    for kwargs, err in ((dict(T=None, dt_fs=10), ValueError),
                        (dict(T=400, dt_fs=None), ValueError),
                        (dict(T=400, dt_fs=10, type_map={1: "Ag", 2: "Xx"}), ValueError)):
        with pytest.raises(err):
            svib_from_trajectory([TINY_DUMP], **kwargs)
    with pytest.raises(FileNotFoundError):
        svib_from_trajectory(["absent.dump"], T=400, dt_fs=10, type_map=TYPE_MAP)


def test_one_trajectory_flag_beside_c_is_singular(tmp_path, capsys):
    cfg = tmp_path / "svib.yaml"
    cfg.write_text(yaml.safe_dump({"traj_file": str(TINY_DUMP)}))
    _, msg = _main(["svib", "-c", str(cfg), "-T", "300"], capsys)
    assert "-T belongs to" in " ".join(msg.split()), msg


def test_the_summary_prints_the_dropped_frame_count(tmp_path, tiny_frames, capsys):
    from entrovamp.cli import main

    path = _write(tmp_path / "dup.dump",
                  tiny_frames[:100] + [tiny_frames[99]] + tiny_frames[100:])
    # the restart frame written twice inside one file: dropped and warned about
    assert main(["svib", str(path), "-T", "400", "--dt-fs", "10", "--type-map",
                 "1:Ag,2:I", "--out", str(tmp_path / "r.json")]) == 0
    captured = capsys.readouterr()
    assert "1 frame(s) dropped as repeated or out of step order" in captured.out
    assert "out of order, accepted" not in captured.out
    assert "WARNING" in captured.err and "dup.dump step 990" in captured.err
    # a step going backwards is accepted only with the flag, and the summary says so
    back = _write(tmp_path / "back.dump",
                  tiny_frames[:120] + [tiny_frames[50]] + tiny_frames[120:])
    assert main(["svib", str(back), "-T", "400", "--dt-fs", "10", "--type-map",
                 "1:Ag,2:I", "--out", str(tmp_path / "b.json"),
                 "--accept-out-of-order-frames"]) == 0
    assert ("1 frame(s) dropped as repeated or out of step order (1 out of order, "
            "accepted)") in capsys.readouterr().out


def test_skip_frames_is_an_index_into_the_deduplicated_record(tmp_path, tiny_frames):
    """skip_frames counts kept frames: with two frames repeated at an early chunk join,
    the window starts at the same STEP as in the clean file."""
    paths = [_write(tmp_path / "c1.dump", tiny_frames[:10]),
             _write(tmp_path / "c2.dump", tiny_frames[8:])]
    dup = svib_from_trajectory(paths, T=400, dt_fs=10, type_map=TYPE_MAP,
                               skip_frames=20)
    assert dup["n_frames_dropped_duplicate"] == 2
    clean = svib_from_trajectory([TINY_DUMP], T=400, dt_fs=10, type_map=TYPE_MAP,
                                 skip_frames=20)
    assert dup["frame_window"] == clean["frame_window"] == [20, 182]
    assert dup["S_J_per_mol_K_of_dos"] == pytest.approx(clean["S_J_per_mol_K_of_dos"],
                                                        rel=1e-12)
