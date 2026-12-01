"""The ``svib`` driver: a velocity trajectory in, a vibrational-entropy report out.

:func:`run_svib` takes a config, :func:`svib_from_trajectory` trajectory files with ``T`` and
``dt_fs``. Both build one DOS (:func:`entrovamp.thermo.vacf_vdos`) and integrate it for the
classical and the quantum oscillator; the top-level values are the selected kind's. Every value
is per mole of atoms: the DOS is per atom (``∫ g dE = 3``), and the report keeps the
``*_of_dos`` keys with ``dos_modes`` beside them. ``low_e_cut`` regulates the ``ln E``
divergence of the trapezoid (0 is allowed with ``quadrature: exact``); ``weight_below_cut`` is
the DOS weight it excluded.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from ._refusal import traceback_if_asked
from .constants import SYMBOL_OF
from .paths import resolve

log = logging.getLogger(__name__)

#: Spectral routes this driver knows: ``vacf`` is velocities -> power spectrum -> DOS.
ROUTES = ("vacf",)

#: With ``segment_frames`` set, stream the record (one segment in memory) instead of loading
#: it; the same numbers either way, and tests/unit/test_svib_stream.py compares the two.
STREAM_SEGMENTS = True


#: Where a mass nobody stated comes from: the standard atomic weight ASE tabulates.
DEFAULT_MASS_SOURCE = "default: ase.data.atomic_masses"


def _symbol(z: int) -> str:
    from ase.data import chemical_symbols
    return SYMBOL_OF.get(int(z)) or chemical_symbols[int(z)]


def element_z(name) -> int:
    """An atomic number from an element symbol (``"Ag"``) or a number (47, ``"47"``)."""
    from ase.data import atomic_numbers, chemical_symbols
    text = str(name).strip()
    if text.isdigit() and 0 < int(text) < len(chemical_symbols):
        return int(text)
    if text in atomic_numbers and text != "X":
        return int(atomic_numbers[text])
    raise ValueError(f"{name!r} is not an element symbol or atomic number")


def _mass_vector(mass_spec, atomic_numbers: np.ndarray, element: str | None) -> np.ndarray:
    """The ``(N,)`` mass vector of :func:`_masses`, without the sources."""
    return _masses(mass_spec, atomic_numbers, element)[0]


def _masses(mass_spec, atomic_numbers: np.ndarray,
            element: str | None) -> tuple[np.ndarray, dict]:
    """An ``(N,)`` mass vector from the config's ``mass_amu`` and the report's ``masses`` block.

    A scalar is accepted for one species only, a mapping must name every species present, and
    None means the standard atomic weights.
    """
    zs = np.asarray(atomic_numbers).ravel()
    present = sorted({int(z) for z in zs})
    if mass_spec is None:
        from ase.data import atomic_masses
        if (element is not None and len(present) == 1
                and _symbol(present[0]) != element):
            raise SystemExit(
                f"the config says element: {element} but the trajectory's only species "
                f"is {_symbol(present[0])} (Z = {present[0]})")
        by_z = {z: float(atomic_masses[z]) for z in present}
        block = {_symbol(z): {"amu": by_z[z], "source": DEFAULT_MASS_SOURCE}
                 for z in present}
        return np.array([by_z[int(z)] for z in zs], dtype=np.float64), block
    if isinstance(mass_spec, dict):
        by_z = {}
        for sym, m in mass_spec.items():
            z = next((zz for zz, s in SYMBOL_OF.items() if s == str(sym)), None)
            if z is None:
                from ase.data import atomic_numbers as ase_z
                z = ase_z.get(str(sym)) if str(sym) != "X" else None
            if z is None:
                raise SystemExit(f"mass_amu names an unknown element {sym!r}")
            by_z[int(z)] = float(m)
        missing = [_symbol(z) for z in present if z not in by_z]
        if missing:
            raise SystemExit(
                f"mass_amu does not give a mass for {missing}, which the trajectory "
                f"contains; a mass-weighted spectrum needs every species")
        block = {_symbol(z): {"amu": by_z[z], "source": "config"} for z in present}
        return np.array([by_z[int(z)] for z in zs], dtype=np.float64), block

    if len(present) != 1:
        names = [SYMBOL_OF.get(z, z) for z in present]
        raise SystemExit(
            f"mass_amu is the single number {mass_spec!r} but the trajectory holds "
            f"{names}; give a mapping {{symbol: mass}} so each species is weighted "
            f"by its own mass")
    if element is not None and SYMBOL_OF.get(present[0]) not in (None, element):
        raise SystemExit(
            f"the config says element: {element} but the trajectory's only species is "
            f"{SYMBOL_OF.get(present[0])} (Z = {present[0]})")
    block = {_symbol(present[0]): {"amu": float(mass_spec), "source": "config"}}
    return np.full(zs.shape[0], float(mass_spec), dtype=np.float64), block


def _type_map(config: dict, spec) -> dict[int, int]:
    """``{lammps type: atomic number}``, from the config or the system spec; never guessed."""
    raw = config.get("type_map")
    if raw is None and spec is not None:
        raw = spec.type_map
    if not raw:
        raise SystemExit(
            "svib needs a type_map ({lammps type: atomic number}) to weight the "
            "spectrum by mass; state it in the config or in the system.yaml beside it")
    return {int(k): int(v) for k, v in dict(raw).items()}


#: The driver's default headline kind, the one that pairs with classical MD; the library
#: functions keep theirs (quantum).
DEFAULT_KIND = "classical"
#: The driver's default quadrature.
DEFAULT_QUADRATURE = "trapezoid"
#: Logged when no level states the kind.
DEFAULT_KIND_WARNING = (
    "svib: no level states the kind, and the svib driver's default kind is classical, "
    "so the headline S/F/U are the classical ones (both kinds are in the report either "
    "way). State it with `kind:` in "
    "the config, `svib_kind:` in system.yaml, or `--kind` on the command line.")


def _select(name: str, cli, config: dict, spec, allowed: tuple[str, ...],
            default: str) -> tuple[str, str]:
    """``(value, where it came from)`` for ``kind`` or ``quadrature``: command line > config >
    system.yaml's ``svib_<name>`` > the default; a None level states nothing."""
    from_spec = None if spec is None else getattr(spec, f"svib_{name}", None)
    for value, source in ((cli, "command line"), (config.get(name), "config"),
                          (from_spec, "system.yaml"), (default, "default")):
        if value is not None:
            if value not in allowed:
                raise SystemExit(f"svib {name} {value!r} ({source}) is not one of "
                                 f"{allowed}")
            return str(value), source
    raise AssertionError("unreachable: the default is never None")


#: ``md_settings`` value of a setting the manifest supplied.
FROM_MANIFEST = "manifest"


def _md_type_map(raw) -> dict[int, int]:
    return {int(k): element_z(v) for k, v in dict(raw).items()}


def _show_type_map(tmap: dict[int, int]) -> str:
    return "{" + ", ".join(f"{t}: {z} ({_symbol(z)})"
                           for t, z in sorted(tmap.items())) + "}"


def resolve_md_run(stated: dict, spec=None, start=None,
                   who: str = "config") -> tuple[dict, dict]:
    """The settings ``md_run: <system>/<run>`` stands for, checked against what ``stated`` holds.

    The run's manifest (``md/`` is ``$ENTROVAMP_MD``, else the nearest one above ``start``) gives
    ``traj_file``, ``dt_fs``, ``T_K``, ``type_map`` and, when the run has ``t_eq_ps`` and no window
    is stated, ``skip_frames``. A stated ``dt_fs``, ``T_K`` or ``type_map`` (or ``spec``'s) must
    agree, or ValueError; a stated window is used, with a warning when it differs. Returns
    ``(settings, record)``, the record holding the report's ``md_*`` keys and ``traj_file``.
    """
    from .data.md_runs import read_md_run

    if stated.get("traj_file") is not None:
        raise ValueError("svib: both md_run and traj_file are given; md_run names the "
                         "run's files, so give one of them")
    run = read_md_run(stated["md_run"], start=start)
    where = f"md_run {run.label} (md/{run.system}/results/manifest.yaml)"
    if not run.has_velocities:
        raise ValueError(f"{where}: the run has no velocities (has_velocities: false); "
                         f"S_vib is computed from vx vy vz")
    md_tmap = _md_type_map(run.type_map)
    settings = {"traj_file": [str(p) for p in run.paths()],
                "dt_fs": float(run.timestep_fs), "T_K": float(run.temperature_K),
                "type_map": md_tmap}
    sources = {"traj_file": FROM_MANIFEST}
    agrees = f"{who}, agrees with the manifest"

    def refuse(key, value, md_key, md_value, by=who):
        raise ValueError(f"{where}: {key} = {value} ({by}) disagrees with the manifest's "
                         f"{md_key} = {md_value}. An MD fact is never overridden: drop "
                         f"the {key}, or correct whichever is wrong")

    for key, md_key in (("dt_fs", "timestep_fs"), ("T_K", "temperature_K")):
        value = stated.get(key)
        if value is None:
            sources[key] = FROM_MANIFEST
        elif abs(float(value) - settings[key]) > 1e-12:
            refuse(key, value, md_key, getattr(run, md_key))
        else:
            sources[key] = agrees
    given = stated.get("type_map")
    if given is None:
        sources["type_map"] = FROM_MANIFEST
    elif _md_type_map(given) != md_tmap:
        refuse("type_map", _show_type_map(_md_type_map(given)), "type_map",
               _show_type_map(md_tmap))
    else:
        sources["type_map"] = agrees
    if spec is not None:
        if (spec.timestep_fs is not None
                and abs(float(spec.timestep_fs) - settings["dt_fs"]) > 1e-12):
            refuse("timestep_fs", spec.timestep_fs, "timestep_fs", run.timestep_fs,
                   by="system.yaml")
        if spec.type_map and _md_type_map(spec.type_map) != md_tmap:
            refuse("type_map", _show_type_map(_md_type_map(spec.type_map)), "type_map",
                   _show_type_map(md_tmap), by="system.yaml")

    cut = run.skip_frames()
    skip, frac = stated.get("skip_frames"), stated.get("start_frac")
    if skip is None and frac is None:
        if cut is not None:
            settings["skip_frames"] = cut
            sources["skip_frames"] = f"{FROM_MANIFEST} (t_eq_ps = {run.t_eq_ps:g})"
    else:
        key, value = ("skip_frames", skip) if skip is not None else ("start_frac", frac)
        if cut is None:
            sources[key] = who
        elif key == "skip_frames" and int(skip) == cut:
            sources[key] = agrees
        else:
            sources[key] = (f"{who}; the manifest's t_eq_ps = {run.t_eq_ps:g} gives "
                            f"skip_frames {cut}")
            log.warning("svib %s: the %s's %s = %s is used, not the manifest's "
                        "t_eq_ps = %g (skip_frames %d)", run.label, who, key, value,
                        run.t_eq_ps, cut)
    record = {"md_run": run.label, "md_files": run.md_files(), "md_settings": sources,
              "traj_file": run.files[0] if len(run.files) == 1 else list(run.files)}
    if run.n_frames_used is not None:
        record["md_n_frames_used"] = run.n_frames_used
    # for the driver's checks against the files; not a report field
    record["n_atoms"] = run.n_atoms
    return settings, record


#: Keys of :func:`resolve_md_run`'s record that are not copied into the report as is.
_MD_RECORD_NOT_REPORTED = ("traj_file", "n_atoms")


def _check_md_counts(md_record, n_frames: int | None = None, lo: int | None = None,
                     n_atoms: int | None = None) -> None:
    """Refuse a record whose atom count, or (cut from ``t_eq_ps``) frames used, is not
    the manifest's: then the manifest and the files disagree."""
    if md_record is None:
        return
    label = md_record["md_run"]
    if n_atoms is not None and md_record.get("n_atoms") not in (None, n_atoms):
        raise SystemExit(f"md_run {label}: the dump has {n_atoms} atoms per frame, the "
                         f"manifest's n_atoms is {md_record['n_atoms']}; the manifest "
                         f"and the files disagree (python md/manifest.py --check)")
    want = md_record.get("md_n_frames_used")
    from_manifest = str(md_record["md_settings"].get("skip_frames", "")).startswith(
        FROM_MANIFEST)
    if n_frames is not None and want is not None and from_manifest \
            and n_frames - lo != want:
        raise SystemExit(f"md_run {label}: the cut at the manifest's t_eq_ps leaves "
                         f"{n_frames - lo} frames of {n_frames} (frames {lo}..), the "
                         f"manifest's n_frames_used is {want}; the manifest and the "
                         f"files disagree (python md/manifest.py --check)")


def run_svib(config: dict, spec=None, kind: str | None = None,
             quadrature: str | None = None, config_path=None) -> dict:
    """Parse velocities, build the DOS once, integrate it for both kinds, and report S, F and U.

    The report has ``"classical"`` and ``"quantum"`` blocks and ``"zpe"``; the top-level
    ``*_of_dos`` values are the headline kind's, chosen by the ``kind`` / ``quadrature``
    arguments > the config > ``spec.svib_*`` > the defaults (``"selected_by"`` says which).
    The config keys are tabulated in docs/contract.md ("svib"); ``md_run`` takes the files and MD
    settings from the run's manifest (:func:`resolve_md_run`). ``skip_frames`` is the index of
    the first frame kept in the de-duplicated record. With ``segment_frames`` the record is
    streamed, one segment in memory; without it the whole record is loaded.
    """
    from .data import parse_lammps_chunks, select_window
    from .thermo import f_vib, s_vib, u_vib, vacf_vdos, zpe
    from .thermo.harmonic import KINDS, QUADRATURES

    route = str(config.get("route", "vacf"))
    if route not in ROUTES:
        raise SystemExit(f"svib route {route!r} is not one of {ROUTES}")
    kind, kind_from = _select("kind", kind, config, spec, KINDS, DEFAULT_KIND)
    quadrature, quadrature_from = _select("quadrature", quadrature, config, spec,
                                          QUADRATURES, DEFAULT_QUADRATURE)
    md_record = None
    if config.get("md_run") is not None:
        try:
            settings, md_record = resolve_md_run(config, spec, start=config_path)
        except (ValueError, FileNotFoundError) as exc:
            traceback_if_asked()
            raise SystemExit(str(exc)) from exc
        config = {**config, **settings}
    for key in ("traj_file", "dt_fs", "T_K", "low_e_cut_eV"):
        if config.get(key) is None:
            raise SystemExit(f"svib config must specify {key!r}")
    if kind_from == "default":
        # after the refusals of a missing key, so a refused config gets the refusal alone
        log.warning(DEFAULT_KIND_WARNING)
    named_files = config["traj_file"]
    if isinstance(named_files, (str, Path)):
        named_files = [named_files]
    if not isinstance(named_files, (list, tuple)) or not named_files or not all(
            isinstance(f, (str, Path)) for f in named_files):
        raise SystemExit(f"svib traj_file must be one dump file or a list of the chunk "
                         f"files of one run, got {config['traj_file']!r}")
    # the same rule s_vib applies, checked before the parse rather than after it
    cut = float(config["low_e_cut_eV"])
    if not (cut > 0.0 or (quadrature == "exact" and cut == 0.0)):
        raise SystemExit(
            f"svib low_e_cut_eV = {config['low_e_cut_eV']!r}: it must be > 0 with the "
            f"trapezoid, and >= 0 with quadrature: exact")
    if config.get("skip_frames") is not None and config.get("start_frac") is not None:
        raise SystemExit("svib config gives both skip_frames and start_frac; they "
                         "name the same frame window two ways, so give one")
    segment_frames = config.get("segment_frames")
    if segment_frames is not None:
        if isinstance(segment_frames, bool) or int(segment_frames) != segment_frames:
            raise SystemExit(f"svib segment_frames must be an integer, got "
                             f"{segment_frames!r}")
        segment_frames = int(segment_frames)
    accept = config.get("accept_out_of_order_frames", False)
    if not isinstance(accept, bool):
        raise SystemExit(f"svib accept_out_of_order_frames must be true or false, got "
                         f"{accept!r}")

    dt_fs = float(config["dt_fs"])
    if (spec is not None and spec.timestep_fs is not None
            and abs(float(spec.timestep_fs) - dt_fs) > 1e-12):
        raise SystemExit(
            f"the config's dt_fs = {dt_fs} disagrees with the system spec's "
            f"timestep_fs = {spec.timestep_fs}. The energy axis is built from it, so "
            f"the two must not drift apart")

    dumps = []
    for given in named_files:
        named = Path(given)
        if not named.is_absolute() and spec is not None:
            named = Path(spec.data_root) / named
        dump = Path(resolve(named))
        if not dump.is_file():
            raise SystemExit(
                f"trajectory does not resolve to a file:\n"
                f"  config:   {given}\n"
                f"  resolved: {dump}\n"
                "Point ENTROVAMP_DATA (or data_roots.yaml) at the root the config's paths "
                "are relative to (system.yaml's data_root is joined under it), then "
                "rerun.")
        dumps.append(dump)

    window = config.get("window", "hann")
    remove_com = bool(config.get("remove_com", True))
    skip = config.get("skip_frames")
    frac = config.get("start_frac")

    def first_kept(n_frames: int) -> int:
        """The first frame kept; select_window is called only when a key asks, since its
        own default drops the leading 30%."""
        if skip is None and frac is None:
            return 0
        try:
            return int(select_window(
                n_frames, start_frac=float(frac or 0.0),
                skip_frames=None if skip is None else int(skip)).start)
        except ValueError as exc:
            traceback_if_asked()
            raise SystemExit(f"svib frame window: {exc}") from exc

    def not_one_run(exc):
        from .data import OutOfOrderFrames
        if isinstance(exc, OutOfOrderFrames):
            # the reader names its argument; the svib user sets it by key or flag
            raise OutOfOrderFrames(f"{exc} (svib: accept_out_of_order_frames: true, or "
                                   f"--accept-out-of-order-frames)") from exc
        if len(dumps) == 1:
            raise exc
        raise SystemExit(f"svib: the {len(dumps)} trajectory files are not one run: "
                         f"{exc}") from exc

    log.info("reading velocities from %s", ", ".join(map(str, dumps)))
    if segment_frames is not None and STREAM_SEGMENTS:
        # streamed frame by frame into the segment accumulator
        from .data import LammpsFrameStream, count_lammps_frames
        from .thermo import SegmentedSpectrum
        stream = LammpsFrameStream(dumps, _type_map(config, spec),
                                   max_frames=config.get("max_frames"),
                                   accept_out_of_order=accept)
        lo = 0
        if skip is not None or frac is not None:
            # the window needs the record's length before the long read: a header count
            try:
                counted = count_lammps_frames(dumps, config.get("max_frames"),
                                              accept_out_of_order=accept)
                lo = first_kept(counted)
            except ValueError as exc:
                not_one_run(exc)
            # the manifest's n_frames_used, refused before the long read
            _check_md_counts(md_record, n_frames=counted, lo=lo)
        acc = None
        try:
            for i, (_step, v) in enumerate(stream):
                if acc is None:
                    _check_md_counts(md_record,
                                     n_atoms=int(stream.atomic_numbers.size))
                    masses, mass_block = _masses(
                        config.get("mass_amu"), stream.atomic_numbers,
                        config.get("element"))
                    acc = SegmentedSpectrum(segment_frames, dt_fs, masses=masses,
                                            window=window, remove_com=remove_com)
                if i >= lo:
                    acc.push(v)
                if (i + 1) % 100_000 == 0:
                    log.info("  %d frames read, %d segments", i + 1, acc.n_segments)
        except ValueError as exc:
            not_one_run(exc)
        n_frames, n_atoms = stream.n_frames, int(stream.atomic_numbers.size)
        if first_kept(n_frames) != lo:
            raise RuntimeError(f"the header count of {dumps} disagrees with the frames "
                               f"streamed ({n_frames}); the window would be misplaced")
        E, g = acc.result()
        record = stream.rule.bookkeeping()
    else:
        # one window over the record needs the whole record in memory
        try:
            parsed = parse_lammps_chunks(dumps, _type_map(config, spec),
                                         max_frames=config.get("max_frames"),
                                         n_workers=config.get("n_workers"),
                                         need_velocities=True, need_positions=False,
                                         accept_out_of_order=accept)
        except ValueError as exc:
            not_one_run(exc)
        vel = parsed["velocities"]
        _check_md_counts(md_record, n_atoms=int(vel.shape[1]))
        masses, mass_block = _masses(config.get("mass_amu"),
                                          parsed["atomic_numbers"], config.get("element"))
        n_frames, n_atoms, _ = vel.shape
        lo = first_kept(n_frames)
        log.info("%d frames x %d atoms (frames %d..%d used); building the DOS",
                 n_frames, n_atoms, lo, n_frames)
        E, g = vacf_vdos(vel[lo:], dt_fs=dt_fs, masses=masses, window=window,
                         remove_com=remove_com, segment_frames=segment_frames)
        record = {k: parsed[k] for k in ("steps_per_frame", "n_dropped",
                                         "n_dropped_at_joins", "n_dropped_unexpected",
                                         "dropped_unexpected", "n_out_of_order",
                                         "out_of_order")}
    n_used = int(n_frames - lo)
    _check_md_counts(md_record, n_frames=int(n_frames), lo=lo)
    unexpected, n_unexpected = record["dropped_unexpected"], record["n_dropped_unexpected"]
    if n_unexpected:
        # beyond the one restart frame at a join: say how many and where
        where = ", ".join(f"{Path(f).name} step {s}" for f, s in unexpected[:5])
        log.warning("svib: dropped %d frame(s) whose step was not after the last kept "
                    "one (beyond a single restart frame at a chunk join): %s%s. The "
                    "record is the frames left, in step order.", n_unexpected, where,
                    "" if n_unexpected <= 5 else f", and {n_unexpected - 5} more")
    if record["n_out_of_order"]:
        # only reached with the opt-in: without it the reader refused them
        log.warning("svib: %d frame(s) of those are not the overlap at a chunk join (a "
                    "step counter that restarted, or frames out of order); dropped "
                    "because accept_out_of_order_frames is set. The report lists them.",
                    record["n_out_of_order"])

    T = float(config["T_K"])
    on_negative = str(config.get("on_negative", "error"))
    blocks, S = {}, None
    for each in KINDS:
        kw = dict(T=T, low_e_cut=cut, on_negative=on_negative, kind=each,
                  quadrature=quadrature)
        s = s_vib(E, g, **kw)
        blocks[each] = {
            "S_J_per_mol_K_of_dos": s["S_J_per_mol_K_of_dos"],
            "F_J_per_mol_of_dos": f_vib(E, g, **kw)["F_J_per_mol_of_dos"],
            "U_J_per_mol_of_dos": u_vib(E, g, **kw)["U_J_per_mol_of_dos"],
        }
        if each == kind:
            S = s   # the ledger (dos_modes, weights) is the same for either kind
    Z = zpe(E, g, low_e_cut=cut, on_negative=on_negative)

    report = {
        "route": route,
        "kind": kind,
        "quadrature": quadrature,
        "selected_by": {"kind": kind_from, "quadrature": quadrature_from},
        "element": config.get("element"),
        "traj_file": (md_record["traj_file"] if md_record is not None
                      else str(config["traj_file"])
                      if isinstance(config["traj_file"], (str, Path))
                      else [str(f) for f in config["traj_file"]]),
        # the record: chunk files joined, frames dropped (in all and at chunk joins),
        # MD steps between kept frames by the dump's TIMESTEP counter
        "n_chunks": len(dumps),
        "n_frames_dropped_duplicate": int(record["n_dropped"]),
        "n_frames_dropped_at_joins": int(record["n_dropped_at_joins"]),
        "steps_per_frame": record["steps_per_frame"],
        "masses": mass_block,
        "n_frames": int(n_frames),
        "n_atoms": int(n_atoms),
        "dt_fs": dt_fs,
        "T_K": T,
        "window": config.get("window", "hann"),
        "remove_com": bool(config.get("remove_com", True)),
        "low_e_cut_eV": cut,
        "on_negative": on_negative,
        # the headline kind's values; keep the `*_of_dos` keys and `dos_modes` unrenamed
        **blocks[kind],
        # both kinds from one spectrum, quadrature and cut; the ZPE is in the quantum F, U only
        "classical": blocks["classical"],
        "quantum": blocks["quantum"],
        "zpe": {"ZPE_J_per_mol_of_dos": Z["ZPE_J_per_mol_of_dos"]},
        "dos_modes": S["dos_modes"],
        "dos_basis": ("per atom: vacf_vdos normalizes an atom-averaged spectrum to "
                      "int g dE = 3 modes, so every value above is per mole of ATOMS"),
        "weight_negative": S["weight_negative"],
        # dE, not the cut, bounds the cut's quadrature error (entrovamp.thermo.harmonic)
        "dE_eV": float(E[1] - E[0]) if E.size > 1 else None,
        "E_max_eV": float(E[-1]),
        "g_at_E0_modes_per_atom_per_eV": float(g[0]),
        # the spectrum's peak, the scale g(0) is judged against (format_svib_summary)
        "g_max_modes_per_atom_per_eV": float(np.max(g)),
        # [start, stop) into the parsed record; segment_frames None is one window
        "frame_window": [lo, int(n_frames)],
        "n_frames_used": n_used,
        "segment_frames": segment_frames,
        "n_segments": 1 if segment_frames is None else n_used // segment_frames,
    }
    if accept:
        # what the opt-in let through; the first ones as (file, last kept step, step)
        report["accept_out_of_order_frames"] = True
        report["n_frames_dropped_out_of_order"] = int(record["n_out_of_order"])
        report["dropped_out_of_order"] = [
            {"file": Path(f).name, "after_step": int(a), "step": int(s)}
            for f, a, s in record["out_of_order"]]
    if md_record is not None:
        # md_run, md_files (relative to md/) and md_settings
        report.update({k: v for k, v in md_record.items()
                       if k not in _MD_RECORD_NOT_REPORTED})
    if config.get("report_weight_below_cut", True):
        report["weight_below_cut"] = S["weight_below_cut"]
    if segment_frames is not None and STREAM_SEGMENTS:
        report["streamed"] = True
    _warn_if_short(report)

    if config.get("out"):
        out = Path(config["out"])
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        report["written_to"] = str(out)
    return report


#: The config-free mode's defaults; the config path keeps its own (trapezoid, a required cut).
TRAJECTORY_DEFAULTS = {
    "kind": "classical",
    "quadrature": "exact",
    "low_e_cut_eV": 0.0,
    "window": "hann",
    "remove_com": True,
    "on_negative": "error",
    "skip_frames": None,
    "start_frac": None,
    "segment_frames": None,
}

#: What ``-T`` is, said when it is missing.
T_REQUIRED = ("-T is required with trajectory files: the temperature of the MD run, in "
              "K (the oscillators' temperature, e.g. -T 300)")
#: What ``--dt-fs`` is, said when it is missing.
DT_REQUIRED = ("--dt-fs is required with trajectory files: the time between SAVED "
               "frames in fs, i.e. the MD timestep times the dump interval (a 2 fs "
               "timestep dumped every 5 steps is --dt-fs 10), not the MD timestep alone")

#: Input this mode reads; extended XYZ is refused (its velocities are not read).
SUPPORTED_INPUT = ("LAMMPS text dumps with velocity columns (`dump ... custom ... id "
                   "type xu yu zu vx vy vz`), one file or the chunk files of one run "
                   "in run order")


def _type_map_message(types: list[int]) -> str:
    syntax = ",".join(f"{t}:<element>" for t in types)
    in_python = ", ".join(f"{t}: '<element>'" for t in types)
    return (f"the dump's type column holds LAMMPS types {types}, which carry no "
            f"chemistry, and a mass-weighted spectrum needs each one's element. Give "
            f"them with --type-map {syntax} on the command line, "
            f"type_map={{{in_python}}} in Python, or a system.yaml whose type_map "
            f"names them (--system)")


def _source(stated, from_spec=None) -> str:
    if stated is not None:
        return "stated"
    return "system.yaml" if from_spec is not None else "default"


def svib_from_trajectory(paths=None, T=None, dt_fs=None, type_map=None, masses=None, *,
                         md_run=None, spec=None,
                         kind=None, quadrature=None, low_e_cut_eV=None,
                         skip_frames=None, start_frac=None, segment_frames=None,
                         window=None, remove_com=None, on_negative=None,
                         max_frames=None, n_workers=None, out=None,
                         accept_out_of_order_frames=None) -> dict:
    """S_vib, F_vib and U_vib, classical and quantum, straight from MD trajectory files.

    Builds the config the arguments describe and runs :func:`run_svib` on it with the defaults
    of :data:`TRAJECTORY_DEFAULTS`; the report adds ``settings``, each setting's value and
    ``"source"`` (``"stated"``, ``"system.yaml"``, ``"default"`` or ``"manifest"``).

    Args:
        paths: one LAMMPS text dump with ``vx vy vz``, or the chunk files of one run in run
            order; relative to the working directory, not the data root.
        T: temperature of the run, K.
        dt_fs: time between saved frames, fs (MD timestep times dump interval).
        md_run: ``"<system>/<run>"`` of the repository's ``md/`` folder, instead of ``paths``
            (:func:`resolve_md_run`).
        type_map: ``{lammps type: element}``, symbol or atomic number; default ``spec.type_map``.
        masses: ``{symbol: amu}`` overriding the standard atomic weight of those species.
        spec: a :class:`~entrovamp.spec.SystemSpec`, for its ``type_map``, ``svib_kind`` /
            ``svib_quadrature`` and the check of ``dt_fs`` against its ``timestep_fs``.
        out: also write the report as JSON here.
        The other keywords: as the svib config keys of the same name.

    Raises ValueError or FileNotFoundError on its own checks; what :func:`run_svib` refuses is
    still a ``SystemExit``.
    """
    from ase.data import atomic_masses

    from .data import dump_types
    from .thermo.harmonic import KINDS, QUADRATURES

    md_record = None
    if md_run is not None:
        if paths is not None:
            raise ValueError("give md_run or trajectory paths, not both: md_run names "
                             "the run's files")
        filled, md_record = resolve_md_run(
            {"md_run": md_run, "T_K": T, "dt_fs": dt_fs, "type_map": type_map,
             "skip_frames": skip_frames, "start_frac": start_frac}, spec,
            who="stated")
        paths, T, dt_fs = filled["traj_file"], filled["T_K"], filled["dt_fs"]
        type_map = filled["type_map"]
        skip_frames = filled.get("skip_frames", skip_frames)
    if paths is None:
        raise ValueError("svib_from_trajectory needs trajectory paths or md_run")
    if T is None:
        raise ValueError(T_REQUIRED)
    if dt_fs is None:
        raise ValueError(DT_REQUIRED)
    if (spec is not None and spec.timestep_fs is not None
            and abs(float(spec.timestep_fs) - float(dt_fs)) > 1e-12):
        raise ValueError(
            f"--dt-fs (dt_fs) = {float(dt_fs):g} disagrees with system.yaml's "
            f"timestep_fs = {spec.timestep_fs}; the energy axis is built from it, so "
            f"one of them is wrong")
    given = [paths] if isinstance(paths, (str, Path)) else list(paths)
    if not given:
        raise ValueError("svib_from_trajectory was given no trajectory files")
    files = []
    for p in given:
        path = Path(p)
        if path.suffix.lower() in (".xyz", ".extxyz"):
            raise ValueError(f"{path}: extended XYZ is not read with its velocities; "
                             f"the supported input is {SUPPORTED_INPUT}")
        if not path.is_file():
            raise FileNotFoundError(f"trajectory file not found: {path}")
        files.append(path.absolute())

    try:
        types = dump_types(files[0])
    except (ValueError, StopIteration) as exc:
        raise ValueError(f"{files[0]}: not readable as a LAMMPS text dump ({exc}); "
                         f"the supported input is {SUPPORTED_INPUT}") from exc
    spec_map = spec.type_map if spec is not None and spec.type_map else None
    tm_source = _source(type_map, spec_map)
    if type_map is None:
        type_map = spec_map
    if not type_map:
        raise ValueError(_type_map_message(types))
    tmap = {int(t): element_z(e) for t, e in dict(type_map).items()}
    missing = [t for t in types if t not in tmap]
    if missing:
        raise ValueError("the type map gives no element for "
                         + ", ".join(f"type {t}" for t in missing)
                         + "; " + _type_map_message(types))

    present = sorted({tmap[t] for t in types})
    stated_masses = {_symbol(element_z(name)): float(m)
                     for name, m in dict(masses or {}).items()}
    absent = sorted(set(stated_masses) - {_symbol(z) for z in present})
    if absent:
        raise ValueError(f"a mass is given for {absent}, which the trajectory does not "
                         f"hold; its species are {[_symbol(z) for z in present]}")
    mass_amu = {_symbol(z): stated_masses.get(_symbol(z), float(atomic_masses[z]))
                for z in present}

    def pick(name, stated, allowed):
        from_spec = None if spec is None else getattr(spec, f"svib_{name}", None)
        value = stated if stated is not None else (
            from_spec if from_spec is not None else TRAJECTORY_DEFAULTS[name])
        if value not in allowed:
            raise ValueError(f"svib {name} {value!r} is not one of {allowed}")
        return value, _source(stated, from_spec)

    kind_v, kind_src = pick("kind", kind, KINDS)
    quad_v, quad_src = pick("quadrature", quadrature, QUADRATURES)
    stated = {"low_e_cut_eV": low_e_cut_eV, "window": window, "remove_com": remove_com,
              "on_negative": on_negative, "skip_frames": skip_frames,
              "start_frac": start_frac, "segment_frames": segment_frames}
    chosen = {k: (v if v is not None else TRAJECTORY_DEFAULTS[k])
              for k, v in stated.items()}
    chosen["low_e_cut_eV"] = float(chosen["low_e_cut_eV"])

    config = {"traj_file": [str(f) for f in files], "dt_fs": float(dt_fs),
              "T_K": float(T), "type_map": tmap, "mass_amu": mass_amu,
              "kind": kind_v, "quadrature": quad_v, **chosen,
              "max_frames": max_frames, "n_workers": n_workers}
    if accept_out_of_order_frames is not None:
        config["accept_out_of_order_frames"] = accept_out_of_order_frames
    report = run_svib(config, spec=spec)

    report["traj_file"] = [str(p) for p in given]
    report["selected_by"] = {"kind": kind_src, "quadrature": quad_src}
    report["masses"] = {
        sym: {"amu": m, "source": "stated" if sym in stated_masses
              else DEFAULT_MASS_SOURCE} for sym, m in mass_amu.items()}
    settings = {
        "T_K": {"value": float(T), "source": "stated"},
        "dt_fs": {"value": float(dt_fs), "source": "stated"},
        "type_map": {"value": {str(t): _symbol(z) for t, z in sorted(tmap.items())},
                     "source": tm_source},
        "kind": {"value": kind_v, "source": kind_src},
        "quadrature": {"value": quad_v, "source": quad_src},
        # always, by the masses in "masses"
        "mass_weighted": {"value": True, "source": "default"},
    }
    for key, value in chosen.items():
        settings[key] = {"value": value, "source": _source(stated[key])}
    if accept_out_of_order_frames is not None:
        settings["accept_out_of_order_frames"] = {"value": accept_out_of_order_frames,
                                                  "source": "stated"}
    if md_record is not None:
        # the manifest's counts against the files (run_svib was handed plain files)
        try:
            _check_md_counts(md_record, n_frames=report["n_frames"],
                             lo=report["frame_window"][0], n_atoms=report["n_atoms"])
        except SystemExit as exc:
            raise ValueError(str(exc)) from None
        report["traj_file"] = md_record["traj_file"]
        report.update({k: v for k, v in md_record.items()
                       if k not in _MD_RECORD_NOT_REPORTED})
        for key, source in md_record["md_settings"].items():
            if key in settings:
                settings[key]["source"] = source
    report["settings"] = settings

    if out:
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        report["written_to"] = str(out)
    return report


#: ``g(0)`` above this fraction of the spectrum's peak (a diffusive mode) gets a line of
#: advice in the summary; a reporting threshold, not a physical constant.
G0_ADVICE_RATIO = 0.01

#: A spectrum coarser than this (eV), i.e. one window shorter than about 4.1 ps, gets a
#: one-line warning that S_vib is not converged at that length; a reporting threshold, not
#: a physical constant. On the quick start's bundled 182-frame slice (data/tiny/, 10 fs per
#: frame) S_vib still rises with the record: 65.09 J/(K mol) at dE = 4.1 meV (the last 100
#: frames), 66.85 at 2.27 meV (all 182), against 67.04 from the 140001-frame run of the
#: same phase at dE = 0.003 meV (Table S8).
DE_WARN_EV = 1.0e-3


def _warn_if_short(report: dict) -> None:
    """One warning line when the spectrum's resolution ``dE`` is coarser than
    :data:`DE_WARN_EV`: the record (or, with ``segment_frames``, each segment) is too short
    for S_vib to be converged. The report itself is not changed."""
    dE = report.get("dE_eV")
    if dE is None or dE <= DE_WARN_EV:
        return
    dt_ps = float(report["dt_fs"]) / 1e3
    segs = report.get("segment_frames")
    frames = int(segs if segs else report["n_frames_used"])
    length = frames * dt_ps
    what = (f"segments of {frames} frames ({length:.3g} ps) give" if segs else
            f"the record is {length:.3g} ps ({frames} frames), which gives")
    log.warning("svib: %s the spectrum a resolution dE = %.3g meV, coarser than %g meV: "
                "S_vib is not converged at this length (dE <= %g meV takes %.3g ps or "
                "more)", what, dE * 1e3, DE_WARN_EV * 1e3, DE_WARN_EV * 1e3,
                length * dE / DE_WARN_EV)


def format_svib_summary(report: dict) -> str:
    """A short human-readable summary of an svib report: both kinds side by side, what the
    spectrum was built from, and ``g(0)`` with advice when it is not small."""
    from .constants import R_GAS

    files = (report["traj_file"] if isinstance(report["traj_file"], list)
             else [report["traj_file"]])
    c, q = report["classical"], report["quantum"]
    settings = report.get("settings", {})

    def how(key):
        source = settings.get(key, {}).get("source")
        return f" ({source})" if source and source != "stated" else ""

    dt = float(report["dt_fs"])
    n_used = int(report["n_frames_used"])
    lo, hi = report["frame_window"]
    masses = ", ".join(f"{sym} {m['amu']:g}" for sym, m in report["masses"].items())
    defaulted = [sym for sym, m in report["masses"].items()
                 if m["source"] not in ("stated", "config")]
    segs = report.get("segment_frames")
    name = {"hann": "Hann", "none": "no"}.get(str(report["window"]).lower(),
                                              str(report["window"]))
    window = (f"one {name} window" if not segs else
              f"{name} window on each of {report['n_segments']} segments of "
              f"{segs} frames")
    cut = float(report["low_e_cut_eV"])
    head = f"S_vib from {', '.join(Path(f).name for f in files)}"
    if len(files) > 1:
        head += f" ({len(files)} files joined)"
    n_dup = int(report.get("n_frames_dropped_duplicate", 0))
    n_join = int(report.get("n_frames_dropped_at_joins", 0))
    n_out = report.get("n_frames_dropped_out_of_order")
    dropped = [f"{n_join} at chunk joins"] if n_join else []
    if n_out:
        dropped.append(f"{int(n_out)} out of order, accepted")
    lines = [
        head,
        f"  {report['n_atoms']} atoms; masses (amu): {masses}"
        + (f" (standard atomic weight: {', '.join(defaulted)})" if defaulted else ""),
        f"  {n_used} of {report['n_frames']} frames used (frames {lo}..{hi - 1}), "
        f"{dt:g} fs between frames, {n_used * dt / 1e3:.3g} ps"
        + (f" ({report['steps_per_frame']} MD steps per frame)"
           if report.get("steps_per_frame") else ""),
        f"  {n_dup} frame(s) dropped as repeated or out of step order"
        + (f" ({'; '.join(dropped)})" if dropped else ""),
        f"  T = {float(report['T_K']):g} K; {window}"
        + (", centre of mass removed" if report["remove_com"] else "")
        + f"; {report['quadrature']} quadrature{how('quadrature')}, "
        + ("no low-energy cut" if cut == 0.0 else f"low-energy cut {cut:g} eV"),
        "",
        f"  {'':24}{'classical':>12}{'quantum':>12}",
        f"  {'S_vib  J/(K mol atoms)':24}{c['S_J_per_mol_K_of_dos']:12.3f}"
        f"{q['S_J_per_mol_K_of_dos']:12.3f}",
        f"  {'S_vib  k_B per atom':24}{c['S_J_per_mol_K_of_dos'] / R_GAS:12.4f}"
        f"{q['S_J_per_mol_K_of_dos'] / R_GAS:12.4f}",
        f"  {'F_vib  kJ/mol atoms':24}{c['F_J_per_mol_of_dos'] / 1e3:12.3f}"
        f"{q['F_J_per_mol_of_dos'] / 1e3:12.3f}",
        f"  {'U_vib  kJ/mol atoms':24}{c['U_J_per_mol_of_dos'] / 1e3:12.3f}"
        f"{q['U_J_per_mol_of_dos'] / 1e3:12.3f}",
        f"  {'ZPE    kJ/mol atoms':24}{'':12}"
        f"{report['zpe']['ZPE_J_per_mol_of_dos'] / 1e3:12.3f}  (in the quantum F, U)",
        f"  headline kind: {report['kind']}{how('kind')}; every value is per mole of "
        f"ATOMS (dos_modes = {report['dos_modes']:g})",
        "",
    ]
    dE = report.get("dE_eV")
    g0 = float(report["g_at_E0_modes_per_atom_per_eV"])
    gmax = report.get("g_max_modes_per_atom_per_eV")
    ratio = g0 / float(gmax) if gmax else None
    lines.append("  energy resolution dE = "
                 + ("n/a" if dE is None else f"{dE * 1e3:.3g} meV")
                 + f"; g(0) = {g0:.3g} modes/(atom eV)"
                 + ("" if ratio is None else f", {ratio:.2g} of the spectrum's peak"))
    if ratio is not None and ratio > G0_ADVICE_RATIO:
        # a diffusive mode is not a vibration (entrovamp.thermo.harmonic)
        lines.append("  finite g(0): diffusive motion is counted as vibration. The integral "
                     "is still finite,")
        lines.append("  but for that part S_vib is the harmonic model's answer, not the "
                     "system's: separating diffusion")
        lines.append("  takes a model such as 2PT, not a low-energy cut")
    lines.append(f"  full report: {report['written_to']}" if report.get("written_to")
                 else "  full report: rerun with --out report.json")
    return "\n".join(lines)
