"""SystemSpec: the schema of an experiment's ``system.yaml``.

A ``system.yaml`` looks like::

    name: MySystem
    data_root: mysystem            # relative paths resolve under the data root
    timestep_fs: 10                # authoritative frame spacing
    type_map: {1: 47, 2: 53}       # LAMMPS type -> atomic number
    contiguous: false              # consecutive files are one trajectory
    max_frames: null               # per-file cap, or null
    sieve_frames: 140000           # decision window, shared by every phase
    start_frac: 0.3                # report window: drop this leading fraction
    skip_frames: 100000            # report window as an absolute cut (either, not both)
    phases:
      alpha: {files: [alpha-400K.dump], temperature_K: 400}
      hcp:
        files: [hcp-400K.dump]
        temperature_K: 400
        first_shell_cn: {Ag: 12}   # crystallographic, per element
        sieve_thresh: {Ag: 0.0}    # optional: the sieve's relative gate, per element
        sieve_floor_J: {Ag: 0.0}   # optional: its absolute floor, J/(K mol)
    blocks:                        # joint training only: npz block order
      - {phase: alpha, npz_block: 0}
      - {phase: hcp, npz_block: 1}
    phase_partition:               # joint training only: head states per phase
      alpha: [0, 1, 2]
      hcp: [3]
    own_motion_window_ps: {S: 300} # optional: switches diagnose's own-motion check on
    svib_kind: classical           # optional: the svib driver's headline kind
    svib_quadrature: exact         # optional: and its quadrature

A phase's entry wins over the system's, per element for the per-element keys; an analysis
config wins over both. Per-element keys must name elements of ``type_map``. The class index of
joint training is the block index, so ``npz_block`` runs 0, 1, ... and the partition names
exactly the block phases.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .constants import SYMBOL_OF
from .thermo.harmonic import KINDS, QUADRATURES

#: Spec keys that no longer exist, with why; refused rather than kept as extras.
REMOVED_KEYS = {
    "cell_mult": ("removed with the cell-entropy estimator S_cell, which the package "
                  "no longer has (the report gives S_atom and S_loc); delete the key"),
}


def _fraction(value, what: str) -> float:
    """``value`` as a fraction in [0, 1), or a ValueError naming ``what``."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {value!r}") from None
    if not 0.0 <= out < 1.0:
        raise ValueError(f"{what} must be in [0, 1), got {value!r}")
    return out


def _report_window(data: dict, what: str) -> dict:
    """``{}``, ``{"skip_frames": n}`` or ``{"start_frac": f}`` from one spec level; both at
    once is refused."""
    frames, frac = data.get("skip_frames"), data.get("start_frac")
    if frames is not None and frac is not None:
        raise ValueError(
            f"{what} states both skip_frames={frames!r} and start_frac={frac!r}; the "
            f"report window is one or the other (an absolute leading cut, or the "
            f"leading fraction to drop)")
    if frames is not None:
        return {"skip_frames": _positive_int(frames, f"{what} skip_frames")}
    if frac is not None:
        return {"start_frac": _fraction(frac, f"{what} start_frac")}
    return {}


def _non_negative(value, what: str) -> float:
    """``value`` as a finite float >= 0, or a ValueError naming ``what``."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be a number, got {value!r}") from None
    if not (math.isfinite(out) and out >= 0.0):
        raise ValueError(f"{what} must be a finite number >= 0, got {value!r}")
    return out


def _known_elements(type_map: dict[int, int]) -> list[str] | None:
    """The element symbols ``type_map`` names, sorted; None (keys then go unchecked) when
    there is no type_map or an atomic number has no symbol."""
    if not type_map or any(z not in SYMBOL_OF for z in type_map.values()):
        return None
    return sorted({SYMBOL_OF[z] for z in type_map.values()})


def _check_elements(mapping: dict, known: list[str] | None, what: str) -> None:
    """Refuse a key of ``mapping`` that is not one of the system's ``known`` elements (it
    would never match the encode cache's element)."""
    if known is None:
        return
    for el in mapping:
        if el not in known:
            raise ValueError(
                f"{what} names element {el!r}, which is not in the system's type_map; "
                f"its elements are {known}")


def _per_element_threshold(data: dict, key: str, where: str,
                           known: list[str] | None = None) -> dict:
    """``data[key]`` as ``{element: threshold >= 0}``, absent ``{}``; a bare number is refused,
    not broadcast. ``where`` names the level in messages."""
    raw = data.get(key)
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(
            f"{where}: {key} must map an element symbol to its value, got {raw!r}")
    out = {str(el): _non_negative(v, f"{where} {key}[{el!r}]")
           for el, v in raw.items()}
    _check_elements(out, known, f"{where} {key}")
    return out


def _one_of(value, allowed: tuple[str, ...], what: str) -> str | None:
    """``value`` as one of ``allowed``; absent (None) stays None."""
    if value is None:
        return None
    if value not in allowed:
        raise ValueError(f"{what} must be one of {allowed}, got {value!r}")
    return str(value)


def _positive_int(value, what: str) -> int:
    """``value`` as a strictly positive int, or a ValueError naming ``what``."""
    try:
        out = int(value)
    except (TypeError, ValueError):
        raise ValueError(f"{what} must be an integer, got {value!r}") from None
    if out != float(value) or out <= 0:
        raise ValueError(f"{what} must be a positive integer, got {value!r}")
    return out


@dataclass(frozen=True)
class PhaseSpec:
    """One phase of a system: its files and conditions.

    ``first_shell_cn`` is the crystallographic first-shell coordination number per element,
    the m at which ``S_loc`` is quoted; a phase with no first shell (a liquid, a superionic
    sublattice) has no entry, and 0 is refused. A phase's report window replaces the system's
    whole window.
    """

    name: str
    files: tuple[str, ...]
    temperature_K: float | None = None
    note: str = ""
    first_shell_cn: dict[str, int] = field(default_factory=dict)
    sieve_thresh: dict[str, float] = field(default_factory=dict)
    sieve_floor_J: dict[str, float] = field(default_factory=dict)
    own_motion_window_ps: dict[str, float] = field(default_factory=dict)
    sieve_frames: int | None = None
    skip_frames: int | None = None
    start_frac: float | None = None


@dataclass(frozen=True)
class BlockSpec:
    """One block of a joint (multi-phase) training set: which phase, which npz block."""
    phase: str
    npz_block: int


@dataclass(frozen=True)
class SystemSpec:
    """One physical system and the trajectories that sample it."""

    name: str
    data_root: str
    phases: dict[str, PhaseSpec]
    timestep_fs: float | None = None
    type_map: dict[int, int] = field(default_factory=dict)
    contiguous: bool = False
    max_frames: int | None = None
    sieve_frames: int | None = None
    skip_frames: int | None = None
    start_frac: float | None = None
    sieve_thresh: dict[str, float] = field(default_factory=dict)
    sieve_floor_J: dict[str, float] = field(default_factory=dict)
    own_motion_window_ps: dict[str, float] = field(default_factory=dict)
    blocks: tuple[BlockSpec, ...] = ()
    phase_partition: dict[str, tuple[int, ...]] = field(default_factory=dict)
    svib_kind: str | None = None
    svib_quadrature: str | None = None
    extras: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: dict) -> "SystemSpec":
        removed = sorted(set(data) & set(REMOVED_KEYS))
        if removed:
            raise ValueError("system spec key(s) removed: " + "; ".join(
                f"{k}: {REMOVED_KEYS[k]}" for k in removed))
        known = {"name", "data_root", "phases", "timestep_fs", "type_map",
                 "contiguous", "max_frames", "sieve_frames",
                 "skip_frames", "start_frac", "sieve_thresh", "sieve_floor_J",
                 "own_motion_window_ps", "blocks", "phase_partition", "svib_kind", "svib_quadrature"}
        missing = {"name", "data_root", "phases"} - set(data)
        if missing:
            raise ValueError(f"system spec is missing required key(s): {sorted(missing)}")
        type_map = {int(k): int(v) for k, v in (data.get("type_map") or {}).items()}
        elements = _known_elements(type_map)

        phases: dict[str, PhaseSpec] = {}
        for pname, pdata in (data["phases"] or {}).items():
            if isinstance(pdata, (str, list, tuple)):      # bare file list shorthand
                pdata = {"files": pdata}
            files = pdata.get("files")
            if not files:
                raise ValueError(f"phase {pname!r} lists no files")
            if isinstance(files, str):
                files = [files]
            cn_raw = pdata.get("first_shell_cn") or {}
            if not isinstance(cn_raw, dict):
                raise ValueError(
                    f"phase {pname!r}: first_shell_cn must map an element symbol to "
                    f"its coordination number, got {cn_raw!r}")
            cn = {str(el): _positive_int(v, f"phase {pname!r} first_shell_cn[{el!r}]")
                  for el, v in cn_raw.items()}
            _check_elements(cn, elements, f"phase {pname!r} first_shell_cn")
            phase_frames = pdata.get("sieve_frames")
            phase_report = _report_window(pdata, f"phase {pname!r}")
            phases[pname] = PhaseSpec(
                name=pname,
                files=tuple(files),
                temperature_K=pdata.get("temperature_K"),
                note=pdata.get("note", ""),
                first_shell_cn=cn,
                sieve_thresh=_per_element_threshold(pdata, "sieve_thresh",
                                                    f"phase {pname!r}", elements),
                sieve_floor_J=_per_element_threshold(pdata, "sieve_floor_J",
                                                     f"phase {pname!r}", elements),
                own_motion_window_ps=_per_element_threshold(
                    pdata, "own_motion_window_ps", f"phase {pname!r}", elements),
                sieve_frames=(None if phase_frames is None else
                              _positive_int(phase_frames,
                                            f"phase {pname!r} sieve_frames")),
                skip_frames=phase_report.get("skip_frames"),
                start_frac=phase_report.get("start_frac"),
            )

        blocks = tuple(BlockSpec(phase=str(b["phase"]), npz_block=int(b["npz_block"]))
                       for b in data.get("blocks", []) or [])
        for b in blocks:
            if b.phase not in phases:
                raise ValueError(
                    f"blocks names phase {b.phase!r}, which is not in phases {sorted(phases)}")
        if [b.npz_block for b in blocks] != list(range(len(blocks))):
            raise ValueError(
                f"blocks must list npz_block 0, 1, ... in order (the block index is the "
                f"class index), got {[b.npz_block for b in blocks]}")
        if len({b.phase for b in blocks}) != len(blocks):
            raise ValueError(
                f"blocks names a phase twice: {[b.phase for b in blocks]}; one class "
                f"per block means one block per phase")
        partition = {str(k): tuple(int(st) for st in v)
                     for k, v in (data.get("phase_partition") or {}).items()}
        if partition and not blocks:
            raise ValueError("phase_partition needs blocks: the class order is the block order")
        for pname in partition:
            if pname not in phases:
                raise ValueError(f"phase_partition names phase {pname!r}, not in phases")
        if blocks and partition and set(partition) != {b.phase for b in blocks}:
            raise ValueError(
                f"phase_partition keys {sorted(partition)} must be exactly the block phases "
                f"{[b.phase for b in blocks]}")

        frames = data.get("sieve_frames")
        report = _report_window(data, f"system {data['name']!r}")
        return cls(
            name=data["name"],
            data_root=str(data["data_root"]),
            phases=phases,
            timestep_fs=data.get("timestep_fs"),
            type_map=type_map,
            contiguous=bool(data.get("contiguous", False)),
            max_frames=data.get("max_frames"),
            sieve_frames=(None if frames is None else
                          _positive_int(frames, "sieve_frames")),
            skip_frames=report.get("skip_frames"),
            start_frac=report.get("start_frac"),
            sieve_thresh=_per_element_threshold(data, "sieve_thresh",
                                                f"system {data['name']!r}", elements),
            sieve_floor_J=_per_element_threshold(data, "sieve_floor_J",
                                                 f"system {data['name']!r}", elements),
            own_motion_window_ps=_per_element_threshold(
                data, "own_motion_window_ps", f"system {data['name']!r}", elements),
            blocks=blocks,
            phase_partition=partition,
            svib_kind=_one_of(data.get("svib_kind"), KINDS, "svib_kind"),
            svib_quadrature=_one_of(data.get("svib_quadrature"), QUADRATURES,
                                    "svib_quadrature"),
            extras={k: v for k, v in data.items() if k not in known},
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SystemSpec":
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"system spec not found: {path}")
        return cls.from_dict(yaml.safe_load(path.read_text()) or {})

    def phase(self, name: str) -> PhaseSpec:
        try:
            return self.phases[name]
        except KeyError:
            raise KeyError(
                f"phase {name!r} is not in system {self.name!r}. "
                f"Available: {sorted(self.phases)}") from None

    def first_shell_cn_for(self, phase: str, element: str) -> int | None:
        """The crystallographic first-shell CN of (phase, element), or None when the spec
        states none; None is not ``m = 0`` (which means "report the unconditioned value")."""
        cn = self.phase(phase).first_shell_cn.get(element)
        return None if cn is None else int(cn)

    def sieve_thresholds_for(self, phase: str, element: str) -> dict:
        """The subset of ``{"sieve_thresh", "sieve_floor_J"}`` the spec states for (phase,
        element), the phase's entry winning; ``{}`` means the package defaults."""
        ph = self.phase(phase)
        out = {}
        for key in ("sieve_thresh", "sieve_floor_J"):
            own, system = getattr(ph, key), getattr(self, key)
            if element in own:
                out[key] = float(own[element])
            elif element in system:
                out[key] = float(system[element])
        return out

    def own_motion_window_ps_for(self, phase: str | None, element: str) -> float | None:
        """The own-motion window in ps for ``element`` (the phase's entry, else the system's);
        None or 0 means the check is off."""
        own = {} if phase is None else self.phase(phase).own_motion_window_ps
        if element in own:
            return float(own[element])
        if element in self.own_motion_window_ps:
            return float(self.own_motion_window_ps[element])
        return None

    def decision_frames(self, phase: str | None = None) -> int | None:
        """The decision (sieve) window in frames: the phase's, else the system's; None means
        the config must state it (there is no default)."""
        if phase is not None:
            own = self.phase(phase).sieve_frames
            if own is not None:
                return int(own)
        return None if self.sieve_frames is None else int(self.sieve_frames)

    def report_window(self, phase: str | None = None) -> dict:
        """The report window, the phase's if it states one, else the system's: ``{}``,
        ``{"skip_frames": n}`` or ``{"start_frac": f}``; ``{}`` leaves ``select_window``'s
        default (drop the leading 30%)."""
        if phase is not None:
            own = self.phase(phase)
            if own.skip_frames is not None:
                return {"skip_frames": int(own.skip_frames)}
            if own.start_frac is not None:
                return {"start_frac": float(own.start_frac)}
        if self.skip_frames is not None:
            return {"skip_frames": int(self.skip_frames)}
        if self.start_frac is not None:
            return {"start_frac": float(self.start_frac)}
        return {}

    def partition_list(self) -> list[list[int]]:
        """The partition's classes in block order (the order the CE and the export read);
        ``[]`` when there is none."""
        if not self.phase_partition:
            return []
        return [list(self.phase_partition[b.phase]) for b in self.blocks]

    def phase_by_block(self) -> list[int]:
        """Block index -> class index; with one class per block this is the identity."""
        return list(range(len(self.blocks)))

    def dt_ns(self, stride: int = 1) -> float:
        """Frame spacing in nanoseconds, derived from ``timestep_fs``."""
        if self.timestep_fs is None:
            raise ValueError(
                f"system {self.name!r} declares no timestep_fs, so dt is unknown")
        return self.timestep_fs * stride * 1e-6
