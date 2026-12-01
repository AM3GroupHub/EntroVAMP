"""The ``svib`` driver: the plumbing between a YAML config and the thermo integrals.

What is worth testing here is exactly what is NOT in :mod:`entrovamp.thermo`: that the
dump is parsed with its velocity columns, that the mass vector and the energy axis are
built from the config and the spec rather than guessed, that every config key reaches
the parameter it names, and that the report states the convention its value is in. The
integrals themselves are gated by tests/unit/test_thermo_*.py, so the central test below is
an EQUALITY against calling `vacf_vdos`/`s_vib` directly on the same velocities: the
driver may add plumbing, never arithmetic.
"""
import json

import numpy as np
import pytest
import yaml

from entrovamp.spec import SystemSpec
from entrovamp.svib import run_svib
from entrovamp.thermo import s_vib, vacf_vdos

DT_FS = 10.0
MASS = 26.9815385


def _write_dump(path, n_frames=64, n_atoms=4, types=None, seed=0):
    """A minimal orthorhombic dump WITH velocity columns.

    The velocities are a damped oscillation plus noise rather than constants: a
    constant velocity field is entirely at E = 0, where the entropy integrand
    diverges, so it would make every number below a property of the low-energy cut
    instead of of the spectrum.
    """
    rng = np.random.default_rng(seed)
    types = types or [1] * n_atoms
    t = np.arange(n_frames)[:, None, None]
    phase = rng.uniform(0, 2 * np.pi, size=(1, n_atoms, 3))
    vel = np.sin(2 * np.pi * t / 8.0 + phase) + 0.1 * rng.standard_normal(
        (n_frames, n_atoms, 3))
    lines = []
    for i in range(n_frames):
        lines += ["ITEM: TIMESTEP", str(i * 10),
                  "ITEM: NUMBER OF ATOMS", str(n_atoms),
                  "ITEM: BOX BOUNDS pp pp pp", "0 10", "0 10", "0 10",
                  "ITEM: ATOMS id type xu yu zu vx vy vz"]
        for a in range(n_atoms):
            v = vel[i, a]
            lines.append(f"{a + 1} {types[a]} {a:.3f} 0.0 0.0 "
                         f"{v[0]:.6f} {v[1]:.6f} {v[2]:.6f}")
    path.write_text("\n".join(lines) + "\n")
    return vel


def _config(tmp_path, **over):
    # `kind: quantum` is stated because the tests below compare against `s_vib`'s own
    # default kind (quantum); the driver's default is classical since 2026-11-14, and
    # the tests of that default delete the key.
    cfg = {
        "route": "vacf",
        "traj_file": "t.dump",
        "element": "Al",
        "mass_amu": MASS,
        "dt_fs": DT_FS,
        "window": "hann",
        "remove_com": True,
        "kind": "quantum",
        "T_K": 933,
        "low_e_cut_eV": 1.0e-12,
        "on_negative": "error",
        "report_weight_below_cut": True,
        "type_map": {1: 13},
    }
    cfg.update(over)
    return cfg


@pytest.fixture
def dump(tmp_path, monkeypatch):
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    return _write_dump(tmp_path / "t.dump")


def test_the_driver_adds_plumbing_not_arithmetic(dump, tmp_path):
    """The report's S is what the two thermo functions give on the same velocities.

    Bit for bit, not to a tolerance: if the driver ever re-scales, re-normalizes or
    re-windows anything on the way, this is the assertion that says so. It is also what
    makes the analytic gates in tests/unit/test_thermo_harmonic.py apply to the driver's
    output rather than only to a function nothing calls.
    """
    from entrovamp.data import parse_lammps_dump

    report = run_svib(_config(tmp_path))
    # the PARSED velocities, not the float64 array they were written from: the dump
    # stores six decimals, so comparing against the generator's own array would only
    # hold to that precision and would hide a rescaling in the last digits
    vel = parse_lammps_dump(tmp_path / "t.dump", {1: 13},
                            need_velocities=True)["velocities"]
    assert vel.shape == dump.shape
    E, g = vacf_vdos(vel, dt_fs=DT_FS, masses=np.full(vel.shape[1], MASS),
                     window="hann", remove_com=True)
    want = s_vib(E, g, T=933.0, low_e_cut=1e-12, on_negative="error")
    assert report["S_J_per_mol_K_of_dos"] == want["S_J_per_mol_K_of_dos"]
    assert report["dos_modes"] == want["dos_modes"]
    assert report["weight_below_cut"] == want["weight_below_cut"]


def test_the_report_states_what_its_per_mol_is_a_mole_of(dump, tmp_path):
    """The defect this key naming exists to prevent: a per-MODE number, one third of
    the per-atom one, under a key that said only "J/(K mol)". So the value key must be
    the `_of_dos` one, `dos_modes` must be beside it saying 3, and the bare key must
    not appear at all."""
    report = run_svib(_config(tmp_path))
    assert "S_J_per_mol_K" not in report
    assert report["S_J_per_mol_K_of_dos"] > 0
    assert report["dos_modes"] == pytest.approx(3.0)
    assert "atom" in report["dos_basis"]
    # F and U travel under the same convention and are reported too
    assert report["F_J_per_mol_of_dos"] < 0 < report["U_J_per_mol_of_dos"]
    assert "F_J_per_mol" not in report and "U_J_per_mol" not in report


def test_every_key_of_the_shipped_config_shape_changes_the_answer(dump, tmp_path):
    """Each knob is forwarded, shown by the answer MOVING when it changes.

    A forwarding test that only checks the call signature passes when a key is read and
    then dropped. These four were each a plausible place for that: `window` and
    `remove_com` go to `vacf_vdos`, `T_K` and `low_e_cut_eV` to `s_vib`.
    """
    base = run_svib(_config(tmp_path))["S_J_per_mol_K_of_dos"]
    assert run_svib(_config(tmp_path, window="none"))["S_J_per_mol_K_of_dos"] != base
    assert run_svib(_config(tmp_path, remove_com=False))["S_J_per_mol_K_of_dos"] != base
    assert run_svib(_config(tmp_path, T_K=300))["S_J_per_mol_K_of_dos"] != base
    # the cut is a lower integration limit: raising it into the grid removes weight and
    # must LOWER a quantum-harmonic entropy, and say how much it removed
    coarse = run_svib(_config(tmp_path, low_e_cut_eV=1.0e-3))
    assert coarse["S_J_per_mol_K_of_dos"] < base
    assert coarse["weight_below_cut"] > run_svib(
        _config(tmp_path))["weight_below_cut"]


def test_the_weight_below_the_cut_can_be_switched_off_but_defaults_on(dump, tmp_path):
    """The quoted S_vib is only meaningful beside the DOS weight the cut excluded, so
    the switch exists to be ON. Off is honoured, because a config may say so."""
    assert "weight_below_cut" in run_svib(_config(tmp_path))
    assert "weight_below_cut" not in run_svib(
        _config(tmp_path, report_weight_below_cut=False))


def test_the_spec_supplies_the_data_root_and_the_type_map(tmp_path, monkeypatch):
    """A config names its trajectory relative to the system's data_root, and a dump's
    type column carries no chemistry -- both come from system.yaml, which is why the
    shipped configs state neither a path prefix nor a type_map."""
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    (tmp_path / "Data" / "X").mkdir(parents=True)
    _write_dump(tmp_path / "Data" / "X" / "t.dump")
    spec_path = tmp_path / "system.yaml"
    spec_path.write_text(yaml.safe_dump({
        "name": "X", "data_root": "Data/X", "timestep_fs": 10, "type_map": {1: 13},
        "phases": {"solid": {"files": ["t.dump"]}}}))
    spec = SystemSpec.from_yaml(spec_path)

    cfg = _config(tmp_path)
    del cfg["type_map"]
    report = run_svib(cfg, spec=spec)
    assert report["S_J_per_mol_K_of_dos"] > 0
    assert report["traj_file"] == "t.dump", "the report records what the config said"


def test_a_dt_that_disagrees_with_the_spec_is_refused(tmp_path, monkeypatch):
    """The energy axis is built from dt_fs, so a stale copy rescales the whole spectrum
    while every number still looks like a number. One campaign's system.yaml carried
    the wrong timestep for the life of a branch, which is how that is known."""
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    _write_dump(tmp_path / "t.dump")
    spec_path = tmp_path / "system.yaml"
    spec_path.write_text(yaml.safe_dump({
        "name": "X", "data_root": ".", "timestep_fs": 6, "type_map": {1: 13},
        "phases": {"solid": {"files": ["t.dump"]}}}))
    with pytest.raises(SystemExit, match="dt_fs"):
        run_svib(_config(tmp_path), spec=SystemSpec.from_yaml(spec_path))


def test_a_scalar_mass_on_a_two_species_trajectory_is_refused(tmp_path, monkeypatch):
    """A scalar is the monatomic case. Broadcasting it over two elements is a
    mass-weighted spectrum with the wrong weights -- which is still a spectrum, and
    still produces an entropy."""
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    _write_dump(tmp_path / "t.dump", types=[1, 1, 2, 2])
    cfg = _config(tmp_path, type_map={1: 47, 2: 53}, element=None)
    with pytest.raises(SystemExit, match="mass_amu"):
        run_svib(cfg)
    # a mapping is how a multi-species record is weighted, and it must be complete
    with pytest.raises(SystemExit, match="mass_amu"):
        run_svib(_config(tmp_path, type_map={1: 47, 2: 53}, element=None,
                         mass_amu={"Ag": 107.87}))
    ok = run_svib(_config(tmp_path, type_map={1: 47, 2: 53}, element=None,
                          mass_amu={"Ag": 107.8682, "I": 126.90447}))
    assert ok["S_J_per_mol_K_of_dos"] > 0


def test_a_config_element_that_contradicts_the_trajectory_is_refused(dump, tmp_path):
    with pytest.raises(SystemExit, match="element"):
        run_svib(_config(tmp_path, element="Ag"))


def test_a_missing_required_key_is_named(dump, tmp_path):
    for key in ("traj_file", "dt_fs", "T_K", "low_e_cut_eV"):
        cfg = _config(tmp_path)
        del cfg[key]
        with pytest.raises(SystemExit, match=key):
            run_svib(cfg)


def test_mass_amu_is_optional_and_defaults_to_the_standard_atomic_weight(dump, tmp_path):
    """Since 2026-11-14: no `mass_amu` means ase.data.atomic_masses for each species
    present, and the report says where every mass came from. A config that states it
    behaves as before (MASS here is Al's standard atomic weight, so the two agree)."""
    from ase.data import atomic_masses

    assert MASS == atomic_masses[13]
    stated = run_svib(_config(tmp_path))
    cfg = _config(tmp_path)
    del cfg["mass_amu"]
    defaulted = run_svib(cfg)
    assert defaulted["S_J_per_mol_K_of_dos"] == stated["S_J_per_mol_K_of_dos"]
    assert stated["masses"] == {"Al": {"amu": MASS, "source": "config"}}
    assert defaulted["masses"] == {"Al": {"amu": MASS,
                                          "source": "default: ase.data.atomic_masses"}}


def test_a_list_of_chunk_files_is_joined_into_one_record(dump, tmp_path, caplog):
    """Each Li3PS4 chain of md/li3ps4/results/ is four chunks, which the configs of
    experiments/entropy_lps reach through `md_run` (tests/unit/test_svib_md_run.py). The
    driver used to refuse a list; it now joins the chunks in the order
    given (entrovamp.data.parse_lammps_chunks, tested in tests/unit/test_svib_trajectory.py).
    Every frame whose step is not after the last kept one is dropped (the reference
    rule). The same file twice contributes no frame the second time, which is not the
    overlap at a join: refused by default; with
    `accept_out_of_order_frames` it is the file once, 64 frames dropped -- and warned
    about."""
    import logging

    base = run_svib(_config(tmp_path))
    with pytest.raises(ValueError, match=r"t\.dump contributes no frame.*"
                                         r"accept_out_of_order_frames: true"):
        run_svib(_config(tmp_path, traj_file=["t.dump", "t.dump"]))
    with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
        twice = run_svib(_config(tmp_path, traj_file=["t.dump", "t.dump"],
                                 accept_out_of_order_frames=True))
    assert twice["S_J_per_mol_K_of_dos"] == base["S_J_per_mol_K_of_dos"]
    assert twice["n_frames_dropped_duplicate"] == 64 == twice["n_frames_dropped_at_joins"]
    assert any("dropped 64 frame(s)" in r.getMessage() for r in caplog.records)
    one = run_svib(_config(tmp_path, traj_file=["t.dump"]))
    assert one["S_J_per_mol_K_of_dos"] == base["S_J_per_mol_K_of_dos"]
    assert one["n_chunks"] == 1 and one["n_frames_dropped_duplicate"] == 0


def test_an_unknown_route_is_refused_rather_than_assumed(dump, tmp_path):
    """`read_dos` preserves a FILE's own mode normalization (per cell, typically),
    while this route fixes it per atom -- a different `dos_modes`, hence a different
    "per mol". So a route this driver does not implement must not fall through to the
    one it does."""
    with pytest.raises(SystemExit, match="route"):
        run_svib(_config(tmp_path, route="dos-file"))


def test_a_trajectory_that_does_not_resolve_says_where_it_looked(dump, tmp_path):
    with pytest.raises(SystemExit, match="ENTROVAMP_DATA"):
        run_svib(_config(tmp_path, traj_file="absent.dump"))


def test_the_report_is_written_as_json_when_out_is_set(dump, tmp_path):
    out = tmp_path / "reports" / "svib.json"
    report = run_svib(_config(tmp_path, out=str(out)))
    assert report["written_to"] == str(out)
    on_disk = json.loads(out.read_text())
    assert on_disk["S_J_per_mol_K_of_dos"] == report["S_J_per_mol_K_of_dos"]
    assert on_disk["dos_modes"] == report["dos_modes"]
    assert "written_to" not in on_disk, "the file does not record its own path"


def test_the_report_carries_the_grid_the_cut_has_to_be_judged_against(dump, tmp_path):
    """What bounds the cut's quadrature error is the grid spacing dE, not the cut, so a
    reader checking whether a given cut was fine enough needs dE and g(0). Both are in
    the report for that reason -- see entrovamp.thermo.harmonic's docstring."""
    report = run_svib(_config(tmp_path))
    assert report["dE_eV"] == pytest.approx(report["E_max_eV"] / 32, rel=1e-9)
    assert report["g_at_E0_modes_per_atom_per_eV"] >= 0.0
    assert report["n_frames"] == 64 and report["n_atoms"] == 4


def test_the_cli_runs_the_driver_and_finds_the_sibling_system_yaml(tmp_path, monkeypatch):
    """`entrovamp svib -c configs/x.yaml` with no `system:` key must still resolve the
    trajectory under the experiment's data_root: the spec is looked for where the
    experiment layout puts it, one level above configs/."""
    from entrovamp.cli import main

    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    (tmp_path / "Data" / "X").mkdir(parents=True)
    _write_dump(tmp_path / "Data" / "X" / "t.dump")
    exp = tmp_path / "experiments" / "demo"
    (exp / "configs").mkdir(parents=True)
    (exp / "system.yaml").write_text(yaml.safe_dump({
        "name": "X", "data_root": "Data/X", "timestep_fs": 10, "type_map": {1: 13},
        "phases": {"solid": {"files": ["t.dump"]}}}))
    cfg = _config(tmp_path, out=str(tmp_path / "svib.json"))
    del cfg["type_map"]
    (exp / "configs" / "svib_solid.yaml").write_text(yaml.safe_dump(cfg))

    assert main(["svib", "-c", str(exp / "configs" / "svib_solid.yaml")]) == 0
    assert json.loads((tmp_path / "svib.json").read_text())["dos_modes"] \
        == pytest.approx(3.0)


# --- opt-in frame window and segment average (2026-11-14) -------------------------
# The AgI S_vib configs use the frame window (frames 0.6..2.0 ns of each record); the
# 2048-frame segment average is the Li3PS4 analysis's estimator, and AgI's until
# 2026-11-14. Both are config-only and default off, so a config without them must
# produce today's report on every field.


def _parsed_velocities(tmp_path):
    from entrovamp.data import parse_lammps_dump

    return parse_lammps_dump(tmp_path / "t.dump", {1: 13},
                             need_velocities=True)["velocities"]


def test_no_new_key_leaves_every_existing_field_as_it_was(dump, tmp_path):
    """Today's report, rebuilt by hand from the unwindowed single-window spectrum."""
    report = run_svib(_config(tmp_path))
    vel = _parsed_velocities(tmp_path)
    E, g = vacf_vdos(vel, dt_fs=DT_FS, masses=np.full(vel.shape[1], MASS))
    want = s_vib(E, g, T=933.0, low_e_cut=1e-12, on_negative="error")
    assert report["S_J_per_mol_K_of_dos"] == want["S_J_per_mol_K_of_dos"]
    assert report["n_frames"] == vel.shape[0]
    assert report["dE_eV"] == float(E[1] - E[0])
    assert report["g_at_E0_modes_per_atom_per_eV"] == float(g[0])
    assert report["segment_frames"] is None and report["n_segments"] == 1
    assert report["frame_window"] == [0, vel.shape[0]]
    assert report["n_frames_used"] == vel.shape[0]


def test_skip_frames_keeps_the_frames_from_that_index_on(dump, tmp_path):
    report = run_svib(_config(tmp_path, skip_frames=20))
    vel = _parsed_velocities(tmp_path)
    assert report["frame_window"] == [20, 64] and report["n_frames_used"] == 44
    assert report["n_frames"] == 64  # what was parsed, unchanged in meaning
    E, g = vacf_vdos(vel[20:], dt_fs=DT_FS, masses=np.full(vel.shape[1], MASS))
    want = s_vib(E, g, T=933.0, low_e_cut=1e-12, on_negative="error")
    assert report["S_J_per_mol_K_of_dos"] == want["S_J_per_mol_K_of_dos"]


def test_start_frac_keeps_the_trailing_fraction(dump, tmp_path):
    report = run_svib(_config(tmp_path, start_frac=0.25))
    assert report["frame_window"] == [16, 64] and report["n_frames_used"] == 48
    assert report["S_J_per_mol_K_of_dos"] == run_svib(
        _config(tmp_path, skip_frames=16))["S_J_per_mol_K_of_dos"]


def test_skip_frames_and_start_frac_together_are_refused(dump, tmp_path):
    with pytest.raises(SystemExit, match="skip_frames.*start_frac|start_frac.*skip_frames"):
        run_svib(_config(tmp_path, skip_frames=10, start_frac=0.2))


@pytest.mark.parametrize("bad", [{"start_frac": 1.0}, {"start_frac": -0.1},
                                 {"skip_frames": 64}, {"skip_frames": -1}])
def test_a_window_outside_the_record_is_refused(dump, tmp_path, bad):
    with pytest.raises((SystemExit, ValueError)):
        run_svib(_config(tmp_path, **bad))


def test_segment_frames_reaches_vacf_vdos(dump, tmp_path):
    report = run_svib(_config(tmp_path, skip_frames=4, segment_frames=16))
    vel = _parsed_velocities(tmp_path)
    assert report["segment_frames"] == 16
    assert report["n_segments"] == 60 // 16 == 3
    assert report["frame_window"] == [4, 64] and report["n_frames_used"] == 60
    E, g = vacf_vdos(vel[4:], dt_fs=DT_FS, masses=np.full(vel.shape[1], MASS),
                     segment_frames=16)
    want = s_vib(E, g, T=933.0, low_e_cut=1e-12, on_negative="error")
    assert report["S_J_per_mol_K_of_dos"] == want["S_J_per_mol_K_of_dos"]
    assert report["dE_eV"] == float(E[1] - E[0])  # the axis of a 16-frame record


@pytest.mark.parametrize("bad", [16.5, True])
def test_a_non_integer_segment_length_is_refused(dump, tmp_path, bad):
    with pytest.raises(SystemExit, match="segment_frames"):
        run_svib(_config(tmp_path, segment_frames=bad))


# --- the quadrature key (2026-11-14) --------------------------------------------------
# `quadrature: exact` integrates the piecewise-linear DOS in closed form (see
# entrovamp.thermo.harmonic); it is config-only, defaults to the trapezoid, and is what
# lets `low_e_cut_eV: 0` through.


def test_the_default_quadrature_is_the_trapezoid_and_the_report_says_so(dump, tmp_path):
    default = run_svib(_config(tmp_path))
    assert default["quadrature"] == "trapezoid"
    stated = run_svib(_config(tmp_path, quadrature="trapezoid"))
    # identical but for the record of WHERE the quadrature came from
    assert default.pop("selected_by") == {"kind": "config", "quadrature": "default"}
    assert stated.pop("selected_by") == {"kind": "config", "quadrature": "config"}
    assert default == stated


@pytest.mark.parametrize("kind", ["quantum", "classical"])
@pytest.mark.parametrize("quadrature,cut", [("trapezoid", 1e-12), ("exact", 0.0),
                                            ("exact", 1e-12)])
def test_the_quadrature_key_reaches_all_three_integrals(dump, tmp_path, kind,
                                                       quadrature, cut):
    from entrovamp.thermo import f_vib, u_vib

    report = run_svib(_config(tmp_path, kind=kind, quadrature=quadrature,
                              low_e_cut_eV=cut))
    assert report["kind"] == kind and report["quadrature"] == quadrature
    assert report["low_e_cut_eV"] == cut
    vel = _parsed_velocities(tmp_path)
    E, g = vacf_vdos(vel, dt_fs=DT_FS, masses=np.full(vel.shape[1], MASS))
    kw = dict(T=933.0, low_e_cut=cut, on_negative="error", kind=kind,
              quadrature=quadrature)
    assert report["S_J_per_mol_K_of_dos"] == s_vib(E, g, **kw)["S_J_per_mol_K_of_dos"]
    assert report["F_J_per_mol_of_dos"] == f_vib(E, g, **kw)["F_J_per_mol_of_dos"]
    assert report["U_J_per_mol_of_dos"] == u_vib(E, g, **kw)["U_J_per_mol_of_dos"]


def test_exact_moves_the_answer_on_the_same_spectrum(dump, tmp_path):
    trap = run_svib(_config(tmp_path, kind="classical"))
    exact = run_svib(_config(tmp_path, kind="classical", quadrature="exact",
                             low_e_cut_eV=0))
    assert exact["S_J_per_mol_K_of_dos"] != trap["S_J_per_mol_K_of_dos"]
    assert exact["weight_below_cut"] == 0.0


def test_an_unknown_quadrature_is_refused_before_the_parse(dump, tmp_path):
    with pytest.raises(SystemExit, match="quadrature"):
        run_svib(_config(tmp_path, quadrature="simpson"))


def test_a_zero_cut_with_the_trapezoid_is_refused_before_the_parse(dump, tmp_path):
    with pytest.raises(SystemExit, match="low_e_cut_eV"):
        run_svib(_config(tmp_path, low_e_cut_eV=0))
    with pytest.raises(SystemExit, match="low_e_cut_eV"):
        run_svib(_config(tmp_path, quadrature="exact", low_e_cut_eV=-1e-12))


# --- both kinds from one run, and which one is the headline (2026-11-14) -------------
# The spectrum is the expensive part, and both oscillators are integrals over it, so
# every report carries the classical and the quantum S, F and U, plus the zero-point
# energy. The top-level S/F/U are the SELECTED kind's (what every existing reader
# reads), chosen by: command line > config `kind` > system.yaml `svib_kind` > the
# driver's default, classical. `quadrature` follows the same ladder.

_BLOCK_KEYS = ("S_J_per_mol_K_of_dos", "F_J_per_mol_of_dos", "U_J_per_mol_of_dos")


def _spec(tmp_path, **extra):
    spec_path = tmp_path / "system.yaml"
    spec_path.write_text(yaml.safe_dump({
        "name": "X", "data_root": ".", "timestep_fs": 10, "type_map": {1: 13},
        "phases": {"solid": {"files": ["t.dump"]}}, **extra}))
    return SystemSpec.from_yaml(spec_path)


@pytest.mark.parametrize("quadrature,cut", [("trapezoid", 1e-12), ("exact", 0.0),
                                            ("exact", 1e-12)])
def test_both_kinds_are_in_every_report_each_equal_to_a_direct_call(dump, tmp_path,
                                                                    quadrature, cut):
    from entrovamp.thermo import f_vib, u_vib, zpe

    report = run_svib(_config(tmp_path, quadrature=quadrature, low_e_cut_eV=cut))
    vel = _parsed_velocities(tmp_path)
    E, g = vacf_vdos(vel, dt_fs=DT_FS, masses=np.full(vel.shape[1], MASS))
    for kind in ("classical", "quantum"):
        kw = dict(T=933.0, low_e_cut=cut, on_negative="error", kind=kind,
                  quadrature=quadrature)
        want = {**s_vib(E, g, **kw), **f_vib(E, g, **kw), **u_vib(E, g, **kw)}
        assert set(report[kind]) == set(_BLOCK_KEYS)
        for key in _BLOCK_KEYS:
            assert report[kind][key] == want[key], (kind, key)
    assert report["zpe"] == {"ZPE_J_per_mol_of_dos": zpe(
        E, g, low_e_cut=cut, on_negative="error")["ZPE_J_per_mol_of_dos"]}
    # the headline is the selected kind's block, bit for bit
    assert report["kind"] == "quantum"
    for key in _BLOCK_KEYS:
        assert report[key] == report["quantum"][key]
    # and the two kinds differ the way the physics says: quantum S above classical
    assert report["quantum"]["S_J_per_mol_K_of_dos"] > report["classical"][
        "S_J_per_mol_K_of_dos"]


def test_a_config_without_kind_now_reports_classical_and_says_so(dump, tmp_path):
    cfg = _config(tmp_path)
    del cfg["kind"]
    report = run_svib(cfg)
    assert report["kind"] == "classical"
    assert report["selected_by"]["kind"] == "default"
    for key in _BLOCK_KEYS:
        assert report[key] == report["classical"][key]
    # the library function keeps its own default: nothing outside the driver moved
    import inspect
    assert inspect.signature(s_vib).parameters["kind"].default == "quantum"


def test_system_yaml_svib_kind_is_used_when_the_config_states_none(dump, tmp_path):
    cfg = _config(tmp_path)
    del cfg["kind"]
    report = run_svib(cfg, spec=_spec(tmp_path, svib_kind="quantum"))
    assert report["kind"] == "quantum"
    assert report["selected_by"]["kind"] == "system.yaml"
    assert report["S_J_per_mol_K_of_dos"] == report["quantum"]["S_J_per_mol_K_of_dos"]


def test_the_config_kind_beats_system_yaml(dump, tmp_path):
    report = run_svib(_config(tmp_path, kind="classical"),
                      spec=_spec(tmp_path, svib_kind="quantum"))
    assert report["kind"] == "classical" and report["selected_by"]["kind"] == "config"


def test_the_command_line_kind_beats_the_config_and_system_yaml(dump, tmp_path):
    report = run_svib(_config(tmp_path, kind="quantum"),
                      spec=_spec(tmp_path, svib_kind="quantum"), kind="classical")
    assert report["kind"] == "classical"
    assert report["selected_by"]["kind"] == "command line"
    assert report["S_J_per_mol_K_of_dos"] == report["classical"]["S_J_per_mol_K_of_dos"]


def test_switching_the_kind_changes_only_the_headline(dump, tmp_path):
    """Both blocks come from the same spectrum whichever kind is selected."""
    q = run_svib(_config(tmp_path), kind="quantum")
    c = run_svib(_config(tmp_path), kind="classical")
    assert q["classical"] == c["classical"] and q["quantum"] == c["quantum"]
    assert q["zpe"] == c["zpe"]
    assert q["S_J_per_mol_K_of_dos"] == c["quantum"]["S_J_per_mol_K_of_dos"]
    assert c["S_J_per_mol_K_of_dos"] == q["classical"]["S_J_per_mol_K_of_dos"]


def test_the_quadrature_follows_the_same_precedence(dump, tmp_path):
    base = _config(tmp_path)
    by_default = run_svib(dict(base))
    assert by_default["quadrature"] == "trapezoid"
    assert by_default["selected_by"]["quadrature"] == "default"
    spec = _spec(tmp_path, svib_quadrature="exact")
    by_spec = run_svib(dict(base), spec=spec)
    assert by_spec["quadrature"] == "exact"
    assert by_spec["selected_by"]["quadrature"] == "system.yaml"
    by_config = run_svib(dict(base, quadrature="trapezoid"), spec=spec)
    assert by_config["quadrature"] == "trapezoid"
    assert by_config["selected_by"]["quadrature"] == "config"
    by_cli = run_svib(dict(base, quadrature="trapezoid"), spec=spec, quadrature="exact")
    assert by_cli["quadrature"] == "exact"
    assert by_cli["selected_by"]["quadrature"] == "command line"
    assert by_cli["S_J_per_mol_K_of_dos"] == by_spec["S_J_per_mol_K_of_dos"]


def test_an_unknown_kind_is_refused_at_every_level(dump, tmp_path):
    with pytest.raises(SystemExit, match="kind"):
        run_svib(_config(tmp_path, kind="semiclassical"))
    with pytest.raises(SystemExit, match="kind"):
        run_svib(_config(tmp_path), kind="semiclassical")
    with pytest.raises(ValueError, match="svib_kind"):
        _spec(tmp_path, svib_kind="semiclassical")
    with pytest.raises(ValueError, match="svib_quadrature"):
        _spec(tmp_path, svib_quadrature="simpson")


def test_the_spec_reads_svib_kind_and_svib_quadrature(tmp_path):
    spec = _spec(tmp_path, svib_kind="classical", svib_quadrature="exact")
    assert spec.svib_kind == "classical" and spec.svib_quadrature == "exact"
    assert "svib_kind" not in spec.extras and "svib_quadrature" not in spec.extras
    bare = _spec(tmp_path)
    assert bare.svib_kind is None and bare.svib_quadrature is None


def test_the_cut_rule_is_checked_against_the_selected_quadrature(dump, tmp_path):
    with pytest.raises(SystemExit, match="low_e_cut_eV"):
        run_svib(_config(tmp_path, quadrature="exact", low_e_cut_eV=0),
                 quadrature="trapezoid")


def _cli_experiment(tmp_path, **cfg_over):
    exp = tmp_path / "experiments" / "demo"
    (exp / "configs").mkdir(parents=True)
    (exp / "system.yaml").write_text(yaml.safe_dump({
        "name": "X", "data_root": ".", "timestep_fs": 10, "type_map": {1: 13},
        "phases": {"solid": {"files": ["t.dump"]}}}))
    cfg = _config(tmp_path, out=str(tmp_path / "svib.json"), **cfg_over)
    del cfg["type_map"]
    path = exp / "configs" / "svib_solid.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("flag,value", [("--kind", "classical"), ("--kind", "quantum"),
                                        ("--quadrature", "exact")])
def test_the_cli_flags_select_the_headline(dump, tmp_path, flag, value):
    from entrovamp.cli import main

    path = _cli_experiment(tmp_path, kind="quantum")
    assert main(["svib", "-c", str(path), flag, value]) == 0
    report = json.loads((tmp_path / "svib.json").read_text())
    key = flag.lstrip("-")
    assert report[key] == value
    assert report["selected_by"][key] == "command line"
    assert report["S_J_per_mol_K_of_dos"] == report[report["kind"]][
        "S_J_per_mol_K_of_dos"]


def test_the_cli_without_flags_leaves_the_config_in_charge(dump, tmp_path):
    from entrovamp.cli import main

    path = _cli_experiment(tmp_path, kind="quantum")
    assert main(["svib", "-c", str(path)]) == 0
    report = json.loads((tmp_path / "svib.json").read_text())
    assert report["kind"] == "quantum" and report["selected_by"]["kind"] == "config"


def test_experiments_readme_documents_every_svib_key_and_the_precedence():
    """The one table a user reads: every key the driver reads, and all four levels."""
    from pathlib import Path

    repo = Path(__file__).resolve().parents[2]
    # the svib section of experiments/README.md moved whole to docs/contract.md
    text = (repo / "docs" / "contract.md").read_text()
    section = text.split("## `svib`", 1)[1].split("\n## ", 1)[0]
    keys = {"traj_file", "dt_fs", "T_K", "mass_amu", "low_e_cut_eV", "kind",
            "quadrature", "route", "window", "remove_com", "segment_frames",
            "skip_frames", "start_frac", "on_negative", "element", "type_map",
            "max_frames", "n_workers", "report_weight_below_cut", "out"}
    for cfg in repo.glob("experiments/*/configs/svib_*.yaml"):
        keys |= set(yaml.safe_load(cfg.read_text()))
    missing = sorted(k for k in keys if f"`{k}`" not in section)
    assert not missing, missing
    for token in ("--kind", "--quadrature", "svib_kind", "svib_quadrature",
                  "`classical`", "`trapezoid`", '"selected_by"'):
        assert token in section, token


def test_the_cli_refuses_an_unknown_kind(dump, tmp_path, capsys):
    from entrovamp.cli import main

    path = _cli_experiment(tmp_path)
    with pytest.raises(SystemExit):
        main(["svib", "-c", str(path), "--kind", "semiclassical"])
    err = capsys.readouterr().err
    # argparse's choices message, so the test cannot pass with the flag absent
    # ("unrecognized arguments" would be the message then)
    assert "argument --kind: invalid choice: 'semiclassical'" in err, err


def test_the_kind_help_states_the_default(capsys):
    from entrovamp.cli import main

    with pytest.raises(SystemExit):
        main(["svib", "--help"])
    out = " ".join(capsys.readouterr().out.split())
    assert "(default: classical)" in out, out


def test_the_config_path_still_prints_json_on_a_terminal(dump, tmp_path, capsys,
                                                         monkeypatch):
    """`-c` keeps its behaviour: the JSON on stdout, whether or not stdout is a
    terminal and whether or not `out:` is set. The summary is the trajectory mode's."""
    import sys

    from entrovamp.cli import main

    path = _cli_experiment(tmp_path, kind="quantum")
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True, raising=False)
    assert main(["svib", "-c", str(path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["kind"] == "quantum" and "settings" not in printed


_DEFAULT_KIND_WARNING = "the svib driver's default kind is classical"


def test_a_defaulted_kind_is_warned_about(dump, tmp_path, caplog):
    """A config with no `kind` gets the classical headline; the run says so, and how to
    state the kind, rather than pick the headline silently."""
    import logging

    cfg = _config(tmp_path)
    del cfg["kind"]
    with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
        run_svib(cfg)
    warned = [r for r in caplog.records
              if r.levelno == logging.WARNING and _DEFAULT_KIND_WARNING in r.getMessage()]
    assert len(warned) == 1
    msg = warned[0].getMessage()
    for token in ("default kind is classical", "both kinds are in the report", "kind:",
                  "svib_kind:", "--kind"):
        assert token in msg, (token, msg)
    assert "2026" not in msg and "before" not in msg, msg


def test_a_refused_config_gets_the_refusal_without_the_kind_warning(caplog):
    """An empty config is refused for its first missing key, with no default-kind
    warning before it: the refusal is the one thing to read."""
    import logging

    with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
        with pytest.raises(SystemExit, match="svib config must specify 'traj_file'"):
            run_svib({})
    assert not [r for r in caplog.records if _DEFAULT_KIND_WARNING in r.getMessage()]


@pytest.mark.parametrize("level", ["config", "system.yaml", "command line"])
def test_no_warning_when_any_level_states_the_kind(dump, tmp_path, caplog, level):
    import logging

    cfg = _config(tmp_path)
    del cfg["kind"]
    spec, kind = None, None
    if level == "config":
        cfg["kind"] = "classical"
    elif level == "system.yaml":
        spec = _spec(tmp_path, svib_kind="classical")
    else:
        kind = "classical"
    with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
        report = run_svib(cfg, spec=spec, kind=kind)
    assert report["selected_by"]["kind"] == level
    assert not [r for r in caplog.records if _DEFAULT_KIND_WARNING in r.getMessage()]
    # the quadrature default did not change, so leaving it out warns about nothing (the
    # 64-frame synthetic record is warned about for its length alone)
    assert report["selected_by"]["quadrature"] == "default"
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING
                and "S_vib is not converged at this length" not in r.getMessage()]


def test_the_cli_prints_the_default_kind_warning_on_stderr(dump, tmp_path, capfd):
    """Through the command, where a user sees it: the warning reaches stderr."""
    from entrovamp.cli import main

    path = _cli_experiment(tmp_path)
    cfg = yaml.safe_load(path.read_text())
    del cfg["kind"]
    path.write_text(yaml.safe_dump(cfg))
    assert main(["svib", "-c", str(path)]) == 0
    assert _DEFAULT_KIND_WARNING in capfd.readouterr().err


@pytest.mark.parametrize("key", ["kind", "quadrature"])
def test_a_null_kind_or_quadrature_means_not_stated(dump, tmp_path, key):
    """`kind: null` (or `--set kind=null`) is "not stated": the next level decides."""
    report = run_svib(_config(tmp_path, **{key: None}),
                      spec=_spec(tmp_path, **{f"svib_{key}": "exact" if key == "quadrature"
                                              else "quantum"}))
    assert report["selected_by"][key] == "system.yaml"
    bare = run_svib(_config(tmp_path, **{key: None}))
    assert bare["selected_by"][key] == "default"


# --- a record too short for its spectrum's resolution -----------------------------------

_SHORT_WARNING = "S_vib is not converged at this length"
TINY_SLICE = (__import__("pathlib").Path(__file__).resolve().parents[2] / "data" / "tiny"
              / "hcp-AgI-400K-slice.dump")


def _svib_cli(capfd, *extra):
    from entrovamp.cli import main
    assert main(["svib", str(TINY_SLICE), "-T", "400", "--dt-fs", "10",
                 "--type-map", "1:Ag,2:I", *extra]) == 0
    return capfd.readouterr()


def test_four_frames_print_one_warning_line_with_the_length_and_the_resolution(capfd):
    """On 4 frames (40 fs) the command printed a full table and S_vib = 11.8 where the
    whole slice gives 66.9, with nothing but the dE line to say so. It now warns in one
    stderr line naming the record's length and dE; the JSON gains no field."""
    got = _svib_cli(capfd, "--skip-frames", "178")
    warned = [ln for ln in got.err.splitlines() if _SHORT_WARNING in ln]
    assert len(warned) == 1, got.err
    line = warned[0]
    assert line.startswith("WARNING: "), line
    assert "0.04 ps" in line and "4 frames" in line and "dE = 103 meV" in line, line
    report = json.loads(got.out)
    assert report["n_frames_used"] == 4
    assert not [k for k in report if "warn" in k.lower()], sorted(report)


def test_the_bundled_slice_warns_as_its_readme_says_its_number_is_not_physical(capfd):
    """182 frames (1.82 ps, dE = 2.27 meV): the quick start's README says the slice
    cannot give a physical number and names its 2.3 meV resolution; the warning agrees."""
    got = _svib_cli(capfd)
    warned = [ln for ln in got.err.splitlines() if _SHORT_WARNING in ln]
    assert len(warned) == 1 and "1.82 ps" in warned[0] and "2.27 meV" in warned[0], got.err
    assert json.loads(got.out)["n_frames_used"] == 182


def test_a_record_resolved_finer_than_the_threshold_is_not_warned(tmp_path, monkeypatch,
                                                                  caplog):
    import logging

    from entrovamp.svib import DE_WARN_EV
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    # 64 frames at 100 fs: 6.4 ps, dE = 0.65 meV
    _write_dump(tmp_path / "t.dump")
    with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
        report = run_svib(_config(tmp_path, dt_fs=100.0))
    assert report["dE_eV"] < DE_WARN_EV
    assert not [r for r in caplog.records if _SHORT_WARNING in r.getMessage()]
    # the same frames at 10 fs (dE = 6.5 meV) are warned
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
        report = run_svib(_config(tmp_path))
    assert report["dE_eV"] > DE_WARN_EV
    assert [r for r in caplog.records if _SHORT_WARNING in r.getMessage()]


def test_with_segments_the_warning_names_the_segment(tmp_path, monkeypatch, caplog):
    """With segment_frames the resolution is the segment's, however long the record."""
    import logging

    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    _write_dump(tmp_path / "t.dump", n_frames=128)
    with caplog.at_level(logging.WARNING, logger="entrovamp.svib"):
        run_svib(_config(tmp_path, segment_frames=32))
    warned = [r.getMessage() for r in caplog.records if _SHORT_WARNING in r.getMessage()]
    assert len(warned) == 1 and "segments of 32 frames (0.32 ps" in warned[0], warned
