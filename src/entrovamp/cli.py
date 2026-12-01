"""The ``entrovamp`` command line: train | encode | entropy | diagnose | svib | export-cv |
plumed | deck.

Every subcommand takes one YAML config (``-c``) with ``--set key=value`` overrides; ``svib`` also
runs on trajectory files with no config. A relative path a config reads is under the data root,
one it writes is under the working directory, and ``system:`` is relative to the config file.
``encode`` is the exception: its ``checkpoint`` is relative to the working directory
(``experiments/quickstart/run/02_encode.sh`` calls it). ``entropy``, ``diagnose`` and ``svib`` read
the experiment's ``system.yaml``: the config's ``system:``, else ``<config>/../../system.yaml``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

from ._refusal import TRACEBACK_ENV  # noqa: F401 -- the tests name it from here
from ._refusal import ConfigKeyError, require_keys
from ._refusal import traceback_if_asked as _traceback_if_asked

SUBCOMMANDS = ("train", "encode", "entropy", "diagnose", "svib", "export-cv", "plumed",
               "deck")


def load_config(path: str) -> dict:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"config not found: {p}")
    try:
        data = yaml.safe_load(p.read_text()) or {}
    except yaml.YAMLError as exc:
        _traceback_if_asked()
        mark = getattr(exc, "problem_mark", None)
        where = "" if mark is None else f" (line {mark.line + 1}, column {mark.column + 1})"
        what = getattr(exc, "problem", None) or str(exc).splitlines()[0]
        raise SystemExit(f"config {p} is not valid YAML: {what}{where}") from exc
    if not isinstance(data, dict):
        raise SystemExit(f"config {p} is not a mapping of keys (a {type(data).__name__})")
    return data


#: The config dict as the drivers name it, and the dotted prefix of a key read through it.
_TOP = {"config": "", "cfg": ""}

#: Where each subcommand reads its config: per source (a module, or ``<module>:<functions>``),
#: the names the user's config or a block of it goes by there, with the dotted prefix of the
#: keys read through it. tests/unit/test_cli.py scans these sources against READ_WHEN_ABSENT.
READ_BY = {
    "train": (
        ("cli.py:_train,_named_spec", _TOP),
        ("train/runner.py", {**_TOP, "train_cfg": "training.", "data_cfg": "data.",
                             "model_cfg": "model."}),
        ("models/lit_module.py", {"train_config": "training.", "loss_config": "loss."}),
        ("models/vampnet.py", {"get_cfg": "model.get."}),
        ("models/feature_head.py:__init__", {"feat": "model.features."}),
    ),
    "encode": (("cli.py:_encode", _TOP), ("encode.py", {**_TOP, "data_cfg": "data."})),
    "entropy": (("cli.py:_entropy,_phase,load_spec,_named_spec", _TOP),
                ("entropy/pipeline.py", _TOP)),
    "diagnose": (("cli.py:_diagnose,_phase,load_spec,_named_spec", _TOP),
                 ("diagnose.py", _TOP),
                 ("diagnose.py:_lag_scan_settings,_lag_scan", {"block": "lag_scan."}),
                 ("entropy/pipeline.py", _TOP)),
    "svib": (("cli.py:_svib", _TOP), ("svib.py", _TOP)),
    "export-cv": (("cli.py:_export_cv,_export_checkpoint,_missing_checkpoint,"
                   "_export_floored_kl,_export_floored_kl_features,_bake_choice", _TOP),),
    # the plumed config IS the write_plumed spec; a deck config holds it under plumed:
    "plumed": (("cli.py:_plumed", _TOP),
               ("cv/plumed.py:write_plumed", {"spec": "", "walls": "walls."})),
    "deck": (("cli.py:_deck,_path_deck", {**_TOP, "spec": "plumed.", "anchors": "anchors."}),
             ("cv/plumed.py:write_plumed,write_plumed_path",
              {"spec": "plumed.", "walls": "plumed.walls."})),
}

#: Keys a driver reads that ``--set`` still warns on when the config does not hold them:
#: ``training.num_epochs`` and ``training.max_epochs`` shadow each other (``max_epochs`` wins).
_WARN_ANYWAY = frozenset({"training.num_epochs", "training.max_epochs"})

_ENTROPY_KEYS = {
    "device", "element", "m", "m_scan", "out", "phase", "probs_file", "sieve_floor_J",
    "sieve_frac", "sieve_frames", "sieve_thresh", "skip_frames", "start_frac", "stride",
    "system", "traj_file", "traj_start"}

#: write_plumed's optional spec keys (cv/plumed.py), at the top of a plumed config and
#: under ``plumed:`` in a deck config.
_PLUMED_SPEC_KEYS = {
    "biasfactor", "colvar", "device", "flush_stride", "fmt", "grid", "header", "height",
    "label", "monitors", "pace", "stride", "walls", "walls.arg"}

#: Per subcommand, the keys its driver reads when the config does not hold them, so ``--set``
#: of one is silent on that subcommand. tests/unit/test_cli.py finds them in the sources READ_BY
#: names: ``<name>.get("x")``, ``<name>.get(key)`` / ``key in <name>`` with ``key`` a constant
#: loop variable or parameter, ``<name>.setdefault("x", ...)`` and ``"x" in <name>``.
READ_WHEN_ABSENT = {
    "train": frozenset({
        "checkpoint_dir", "init_from", "phase", "resume", "system",
        "data", "data.cache_dir", "data.contiguous", "data.data_root",
        "data.features_dir", "data.lag", "data.max_frames",
        "data.max_frames_per_file", "data.mix_blocks", "data.npz_path", "data.phase",
        "data.split_mode", "data.test_frac", "data.train_ratio", "data.type_map",
        "data.val_frac", "data.val_ratio", "data.xyz_files",
        "loss", "loss.ce_element", "loss.ce_endpoints", "loss.ce_eps", "loss.lambda_ce",
        "loss.loss_weights", "loss.phase_by_block", "loss.phase_partition", "loss.vamp2",
        "loss.vamp2_eps",
        "model", "model.encoder_type", "model.features", "model.features.dim",
        "model.features.hidden",
        "model.features.sd_floor", "model.get", "model.get.cutoff_inner", "model.get.dim",
        "model.get.max_radius", "model.get.n_layers", "model.get.num_heads",
        "model.get.num_rbf", "model.get.smooth_cutoff", "model.head_hidden_dim",
        "model.num_states_per_element", "model.use_pbc",
        "training", "training.accelerator", "training.anneal_epochs",
        "training.batch_size", "training.check_val_every_n_epoch",
        "training.checkpoint_dir", "training.default_root_dir", "training.devices",
        "training.enable_progress_bar", "training.eta_min", "training.gradient_clip_val",
        "training.learning_rate", "training.limit_train_batches",
        "training.limit_val_batches", "training.log_every_n_steps",
        "training.lr_warmup_epochs", "training.num_workers", "training.precision",
        "training.seed", "training.task_name", "training.weight_decay"}),
    "encode": frozenset({
        "batch_size", "checkpoint", "device", "out_dir", "data", "data.cache_dir",
        "data.contiguous",
        "data.data_root", "data.max_frames", "data.traj_npz", "data.type_map",
        "data.xyz_files"}),
    "entropy": frozenset(_ENTROPY_KEYS | {"run_dir"}),
    "diagnose": frozenset(_ENTROPY_KEYS | {"run_dir"} | {
        "checkpoint", "conf_thresh", "diagnose_out", "dt_ps", "entropy", "figures",
        "gap_max", "lag_scan", "lag_scan.dense_upto_frames", "lag_scan.lag_max",
        "lag_scan.lag_min", "lag_scan.n", "lag_scan.thresh", "lag_scan.tmax_ps", "log",
        "own_motion_cut", "own_motion_window_ps", "own_motion_wyckoff_frac",
        "rare_occupancy", "traj_npz", "traj_root"}),
    "svib": frozenset({
        "T_K", "accept_out_of_order_frames", "dt_fs", "element", "kind",
        "low_e_cut_eV", "mass_amu", "max_frames", "md_run", "n_workers", "on_negative",
        "out", "quadrature", "remove_com", "report_weight_below_cut", "route",
        "segment_frames", "skip_frames", "start_frac", "traj_file", "type_map",
        "window"}),
    "export-cv": frozenset({
        "anchor_frames", "atomic_types", "bake", "batch_size", "checkpoint",
        "description", "device", "eps", "features", "format", "kind", "manifest",
        "n_states", "name", "npz_path", "out", "out_dir", "q_ref_recorded",
        "q_ref_target_frames", "references", "run", "symbol", "test_frac", "val_frac"}),
    "plumed": frozenset(_PLUMED_SPEC_KEYS | {"out"}),
    "deck": frozenset({"anchors", "anchors.manifest", "anchors.source", "ends", "export",
                       "kappa_rule", "kind", "out", "plumed"}
                      | {f"plumed.{k}" for k in _PLUMED_SPEC_KEYS}),
}


#: Mappings whose own keys are data (an element, a type number, a phase), not settings:
#: ``--set mass_amu.Ag=107.87`` is silent wherever ``mass_amu`` itself is read.
_FREE_MAPPINGS = frozenset({
    "mass_amu", "type_map", "data.type_map", "model.num_states_per_element",
    "loss.loss_weights", "q_ref_recorded", "features"})


def _silent(cmd: str | None, key: str) -> bool:
    """Is ``--set key`` read by subcommand ``cmd`` when the config does not hold it:
    listed in ``READ_WHEN_ABSENT[cmd]``, or under a listed free mapping."""
    keys = READ_WHEN_ABSENT.get(cmd, ())
    parts = key.split(".")
    return key in keys or any(
        ".".join(parts[:i]) in keys and ".".join(parts[:i]) in _FREE_MAPPINGS
        for i in range(1, len(parts)))


def _held(cfg: dict, parts: list[str]) -> bool:
    """Does ``cfg`` already hold the dotted key ``parts`` (with any value, null too)?"""
    probe = cfg
    for part in parts:
        if not isinstance(probe, dict) or part not in probe:
            return False
        probe = probe[part]
    return True


def apply_overrides(cfg: dict, overrides: list[str] | None,
                    cmd: str | None = None) -> dict:
    """Apply ``--set dotted.key=value`` overrides (values parsed as YAML) to ``cfg`` in place.

    Overriding into a non-mapping is refused. A key the config does not hold is applied with
    one line on stderr, unless subcommand ``cmd`` reads it when absent (:func:`_silent`).
    """
    for item in overrides or []:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        parts = key.split(".")
        held = _held(cfg, parts)
        node = cfg
        for part in parts[:-1]:
            nxt = node.setdefault(part, {})
            if not isinstance(nxt, dict):
                raise SystemExit(f"--set {key}: {part!r} is {type(nxt).__name__}, "
                                 f"not a mapping")
            node = nxt
        node[parts[-1]] = yaml.safe_load(raw)
        if not held and not _silent(cmd, key):
            print(f"entrovamp: --set {key}: not in the config; applied anyway. Check the "
                  f"spelling: a key the subcommand does not read changes nothing",
                  file=sys.stderr)
    return cfg


def _named_spec(cfg: dict, config_path: str | Path | None):
    """The spec a config names with ``system:`` (relative to the config file), or None."""
    from .spec import SystemSpec
    named = cfg.get("system")
    if not named:
        return None
    named = Path(named)
    if not named.is_absolute() and config_path is not None:
        named = Path(config_path).resolve().parent / named
    return SystemSpec.from_yaml(named)


def load_spec(cfg: dict, config_path: str | Path | None):
    """The experiment's ``SystemSpec``: the config's ``system:``, else the sibling one, else
    None (no per-system defaults)."""
    from .spec import SystemSpec
    if cfg.get("system"):
        return _named_spec(cfg, config_path)
    if config_path is None:
        return None
    sibling = Path(config_path).resolve().parent.parent / "system.yaml"
    return SystemSpec.from_yaml(sibling) if sibling.is_file() else None


def _not_a_tip(record) -> bool:
    """False for Lightning's "Tip: ... try installing ..." lines (an advertisement)."""
    return not str(record.msg).lstrip("\N{ELECTRIC LIGHT BULB} ").startswith("Tip:")


def _quiet_lightning_tips() -> None:
    """Drop the advertisement lines the trainer prints at rank zero, by a filter on the
    loggers they are written to; no setting of the training changes."""
    import logging
    for name in ("lightning.pytorch.utilities.rank_zero",
                 "lightning.fabric.utilities.rank_zero"):
        logger = logging.getLogger(name)
        if _not_a_tip not in logger.filters:
            logger.addFilter(_not_a_tip)


def _train(cfg: dict, path: Path | None = None) -> str:
    from .train import run_training
    _quiet_lightning_tips()
    # only a named spec: a training config's own `data:` block says what it reads
    try:
        spec = _named_spec(cfg, path)
        _check_phase("train", cfg.get("phase"), spec)
        best = run_training(cfg, checkpoint_dir=cfg.get("checkpoint_dir"), spec=spec,
                            phase=cfg.get("phase"), resume=cfg.get("resume"),
                            init_from=cfg.get("init_from"))
    except (ValueError, FileNotFoundError) as exc:
        _traceback_if_asked()
        # a refusal or a missing file is a message; anything else keeps its traceback
        msg = str(exc)
        if "num_samples=0" in msg:
            # torch's sampler on an empty training set, where the runner's own check
            # (per-site data) did not see it: no (t, t + lag) pair fits
            msg = ("no training pair: data.lag (in frames) must be shorter than the "
                   f"training split, train_ratio x the number of frames (torch: {msg})")
        raise SystemExit(f"entrovamp train: {msg}") from exc
    return str(best)


def _encode(cfg: dict, path: Path | None = None) -> str:
    from .encode import run_encode
    try:
        return str(run_encode(cfg, device=cfg.get("device", "cpu")))
    except (ConfigKeyError, ValueError, FileNotFoundError) as exc:
        _traceback_if_asked()
        # a refusal or a missing file is a message; anything else keeps its traceback
        raise SystemExit(f"entrovamp encode: {exc}") from exc


def _phase(cfg: dict, spec) -> str | None:
    """The config's ``phase``, else the spec's only phase when it has exactly one, so
    one config reads the same under ``entropy`` and ``diagnose``."""
    phase = cfg.get("phase")
    if phase is None and spec is not None and len(spec.phases) == 1:
        phase = next(iter(spec.phases))
    return phase


def _check_phase(cmd: str, phase: str | None, spec) -> None:
    """Refuse, in one line, a config ``phase:`` the system spec does not have."""
    if phase is None or spec is None or phase in spec.phases:
        return
    raise SystemExit(f"entrovamp {cmd}: the config's phase: {phase!r} is not a phase of "
                     f"system.yaml (system {spec.name!r} has {sorted(spec.phases)}); "
                     f"rename it in the config, or the phase in system.yaml")


def _entropy(cfg: dict, path: Path | None = None) -> str:
    """The entropy report; `m`, both windows and the sieve thresholds default from the system
    spec, a key present in the config wins. Without `out` it goes to the run folder's
    `entropy/`, else one stderr line says nothing was written."""
    from .entropy.pipeline import run_entropy
    try:
        # inside the try: a malformed system.yaml is a refusal
        spec = load_spec(cfg, path)
        phase = _phase(cfg, spec)
        _check_phase("entropy", phase, spec)
        report = run_entropy(cfg, spec=spec, phase=phase)
    except (ConfigKeyError, ValueError, FileNotFoundError) as exc:
        _traceback_if_asked()
        # a refusal or a missing file is a message; anything else keeps its traceback
        raise SystemExit(f"entrovamp entropy: {exc}") from exc
    if not report.get("written_to"):
        _say_not_written("entropy", "entropy report", "out", cfg, "entropy")
    return json.dumps(report, indent=2, sort_keys=True)


def _say_not_written(cmd: str, what: str, key: str, cfg: dict, folder: str) -> None:
    """One stderr line when a report went nowhere, with the two ways to keep it."""
    from .paths import resolve
    from .runs import run_folder
    where = run_folder(resolve(cfg["run_dir"])) / folder
    print(f"entrovamp {cmd}: no {what} written (printed only): set `{key}:` in the "
          f"config, or create {where}/ (scripts/link_run.py and a first `entrovamp "
          f"encode` make it) to have it written there", file=sys.stderr)


def _diagnose(cfg: dict, path: Path | None = None) -> str:
    """Are these states usable? The short form; the JSON goes where
    :func:`entrovamp.diagnose.run_diagnose` puts it, else one stderr line says it went nowhere."""
    from .diagnose import format_diagnosis, run_diagnose
    try:
        # inside the try: a malformed system.yaml is a refusal
        spec = load_spec(cfg, path)
        phase = _phase(cfg, spec)
        _check_phase("diagnose", phase, spec)
        report = run_diagnose(cfg, spec=spec, phase=phase)
    except (ConfigKeyError, ValueError, FileNotFoundError) as exc:
        _traceback_if_asked()
        # a refusal or a missing file is a message; anything else keeps its traceback
        raise SystemExit(f"entrovamp diagnose: {exc}") from exc
    if not report.get("written_to"):
        _say_not_written("diagnose", "diagnosis", "diagnose_out", cfg, "diagnose")
    return format_diagnosis(report)


def _figures_only(json_path: str) -> int:
    """``entrovamp diagnose --figures-only DIAGNOSIS_JSON``: redraw an existing diagnosis's
    figures beside it and say which were written and why any was skipped."""
    from .diagnose_figures import redraw_figures
    path = Path(json_path)
    if not path.is_file():
        raise SystemExit(f"entrovamp diagnose: no diagnosis at {path}")
    res = redraw_figures(path)
    for name in res["written"]:
        print(f"wrote {path.parent / name}")
    for kind, why in res["skipped"].items():
        print(f"skipped {kind}: {why}")
    return 0


def _svib(cfg: dict, path: Path | None = None, kind: str | None = None,
          quadrature: str | None = None) -> str:
    """S_vib, F_vib and U_vib, classical and quantum, from a config
    (:func:`entrovamp.svib.run_svib`); the driver's warnings go to stderr, the JSON to stdout."""
    import logging

    from .svib import run_svib
    logger = logging.getLogger("entrovamp.svib")
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter("WARNING: %(message)s"))
    logger.addHandler(handler)
    try:
        # the config's path: an `md_run` finds the md/ folder above it
        report = run_svib(cfg, spec=load_spec(cfg, path), kind=kind,
                          quadrature=quadrature, config_path=path)
    except ValueError as exc:
        _traceback_if_asked()
        # the reader's refusals of a record are exceptions for API users; here, a message
        raise SystemExit(f"entrovamp svib: {exc}") from exc
    finally:
        logger.removeHandler(handler)
    return json.dumps(report, indent=2, sort_keys=True)


#: ``svib``'s trajectory-mode flags: (argparse dest, flag as typed); refused with ``-c``.
_SVIB_TRAJ_FLAGS = (("T_K", "-T"), ("dt_fs", "--dt-fs"), ("type_map", "--type-map"),
                    ("mass", "--mass"), ("skip_frames", "--skip-frames"),
                    ("start_frac", "--start-frac"), ("segment_frames", "--segment-frames"),
                    ("low_e_cut", "--low-e-cut"), ("out", "--out"), ("system", "--system"),
                    ("accept_out_of_order_frames", "--accept-out-of-order-frames"))


def _add_svib_flags(sp: argparse.ArgumentParser) -> None:
    """``svib``'s flags: the kind / quadrature precedence, and the trajectory mode."""
    from .svib import SUPPORTED_INPUT
    from .thermo.harmonic import KINDS, QUADRATURES
    sp.add_argument("--kind", choices=KINDS, default=None,
                    help="headline kind (both are always computed); beats the "
                         "config's `kind` and system.yaml's `svib_kind` (default: "
                         "classical)")
    sp.add_argument("--quadrature", choices=QUADRATURES, default=None,
                    help="quadrature for both kinds; beats the config's "
                         "`quadrature` and system.yaml's `svib_quadrature` (default: "
                         "trapezoid with -c, exact with TRAJ files)")
    sp.add_argument("traj", nargs="*", metavar="TRAJ",
                    help=f"trajectory mode, no config: {SUPPORTED_INPUT}. Needs -T and "
                         f"--dt-fs, and --type-map (or --system)")
    g = sp.add_argument_group("trajectory mode (TRAJ files instead of -c)")
    g.add_argument("-T", dest="T_K", type=float, default=None, metavar="K",
                   help="temperature of the MD run, K (required)")
    g.add_argument("--dt-fs", dest="dt_fs", type=float, default=None, metavar="FS",
                   help="time between SAVED frames in fs = MD timestep x dump interval "
                        "(required)")
    g.add_argument("--type-map", dest="type_map", default=None, metavar="T:EL,...",
                   help="element of each LAMMPS type, e.g. --type-map 1:Si,2:O (a "
                        "symbol or an atomic number)")
    g.add_argument("--mass", default=None, metavar="EL:AMU,...",
                   help="masses that should not be the standard atomic weight, e.g. "
                        "--mass Si:28.0855; the rest default to ase.data.atomic_masses")
    g.add_argument("--skip-frames", dest="skip_frames", type=int, default=None,
                   metavar="N", help="index of the first frame kept, from 0, in the "
                                     "record after repeated frames are dropped "
                                     "(default: 0). Frames with time strictly after "
                                     "t_eq: N = floor(1000 * t_eq_ps / dt_fs) + 1")
    g.add_argument("--start-frac", dest="start_frac", type=float, default=None,
                   metavar="F", help="drop the leading fraction F of the frames instead")
    g.add_argument("--segment-frames", dest="segment_frames", type=int, default=None,
                   metavar="N", help="average the spectrum over segments of N frames, "
                                     "STREAMED: one segment in memory (N x atoms x 24 "
                                     "bytes). Default: one window over the whole "
                                     "record, which is loaded: about frames x atoms x "
                                     "100 bytes at the peak (the float32 record plus "
                                     "~3.7 float64 working copies, measured)")
    g.add_argument("--low-e-cut", dest="low_e_cut", type=float, default=None,
                   metavar="EV", help="lower integration limit, eV (default: 0, with "
                                      "the exact quadrature)")
    g.add_argument("--out", default=None, metavar="JSON",
                   help="write the full report here and print a summary")
    g.add_argument("--system", default=None, metavar="SYSTEM_YAML",
                   help="an experiment's system.yaml, for its type_map, svib_kind / "
                        "svib_quadrature, and the check of --dt-fs against its "
                        "timestep_fs")
    g.add_argument("--accept-out-of-order-frames", dest="accept_out_of_order_frames",
                   action="store_true", default=None,
                   help="drop, count and report frames whose step is not after the last "
                        "kept one although they are not the overlap at a chunk join (a "
                        "step counter that restarted, frames out of order). Default: "
                        "such a record is refused, naming the file and the steps")


def _pairs(raw: str, flag: str) -> dict[str, str]:
    """``"1:Si,2:O"`` -> ``{"1": "Si", "2": "O"}``; malformed input is a usage error."""
    out = {}
    for item in raw.split(","):
        key, sep, value = item.strip().partition(":")
        if not sep or not key.strip() or not value.strip():
            raise ValueError(f"{flag} expects KEY:VALUE pairs separated by commas, got "
                             f"{raw!r}")
        out[key.strip()] = value.strip()
    return out


def _svib_trajectory(sp: argparse.ArgumentParser, args) -> int:
    """``entrovamp svib TRAJ ... -T K --dt-fs FS``: S_vib with no config file. Prints the
    summary when stdout is a terminal or ``--out`` is given, else the JSON."""
    import logging

    from .svib import (DT_REQUIRED, T_REQUIRED, format_svib_summary,
                       svib_from_trajectory)
    if args.overrides:
        sp.error("--set overrides an entry of a config (-c); with TRAJ files, use the "
                 "flags")
    looks_like_config = [t for t in args.traj if t.endswith((".yaml", ".yml"))]
    if looks_like_config:
        sp.error(f"{looks_like_config[0]} looks like a config: pass it as -c "
                 f"{looks_like_config[0]}")
    if args.T_K is None:
        sp.error(T_REQUIRED)
    if args.dt_fs is None:
        sp.error(DT_REQUIRED)
    try:
        type_map = None if args.type_map is None else {
            int(k): v for k, v in _pairs(args.type_map, "--type-map").items()}
        masses = None if args.mass is None else {
            k: float(v) for k, v in _pairs(args.mass, "--mass").items()}
    except ValueError as exc:
        sp.error(str(exc) if "expects" in str(exc) else
                 f"--type-map types are integers and --mass masses numbers ({exc})")
    spec = None
    if args.system:
        from .spec import SystemSpec
        spec = SystemSpec.from_yaml(args.system)

    logger = logging.getLogger("entrovamp.svib")
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.WARNING)
    handler.setFormatter(logging.Formatter("WARNING: %(message)s"))
    logger.addHandler(handler)
    try:
        report = svib_from_trajectory(
            args.traj, T=args.T_K, dt_fs=args.dt_fs, type_map=type_map, masses=masses,
            spec=spec, kind=args.kind, quadrature=args.quadrature,
            low_e_cut_eV=args.low_e_cut, skip_frames=args.skip_frames,
            start_frac=args.start_frac, segment_frames=args.segment_frames,
            out=args.out, accept_out_of_order_frames=args.accept_out_of_order_frames)
    except (ValueError, OSError) as exc:
        _traceback_if_asked()
        # the function's refusals are exceptions for API users; here, a message
        raise SystemExit(f"entrovamp svib: {exc}") from exc
    finally:
        logger.removeHandler(handler)
    if args.out or sys.stdout.isatty():
        print(format_svib_summary(report))
    else:
        print(json.dumps(report, indent=2, sort_keys=True))
    return 0


def _export_checkpoint(cfg: dict) -> Path:
    """The checkpoint an ``export-cv`` config names (not checked for existence): with
    ``run: <system>/<run>``, the bare file name ``checkpoint`` in that run folder's ``models/``
    (:func:`entrovamp.paths.resolve_run`); without, a path under the data root."""
    from .paths import resolve, resolve_run
    from .runs import MODELS
    if cfg.get("run") is None:
        return resolve(cfg["checkpoint"])
    name = str(cfg["checkpoint"])
    if "/" in name or "\\" in name:
        raise SystemExit(f"export-cv: with run: {cfg['run']!r} the checkpoint is a file "
                         f"name in the run folder's {MODELS}/, got the path {name!r}")
    return resolve_run(cfg["run"]) / MODELS / name


def _missing_checkpoint(cfg: dict, ckpt: Path) -> SystemExit:
    """The refusal for a checkpoint that is not there, naming where it was looked for."""
    if cfg.get("run") is None:
        return SystemExit(f"export-cv: checkpoint not found: {ckpt} "
                          f"(from {cfg['checkpoint']!r}, relative to the data root)")
    return SystemExit(f"export-cv: checkpoint not found: {ckpt} (run: {cfg['run']!r}, "
                      f"under the run root; link the run folder with the experiment's "
                      f"run/01_fetch.sh, or scripts/link_run.py)")


def _export_cv(cfg: dict, path: Path | None = None) -> str:
    """Build the softmax-entropy CV from a checkpoint and export it (``kind: floored_kl``:
    :func:`_export_floored_kl`).

    A named ``system:`` is checked: a joint system's ``phase_partition`` must cover exactly the
    ``n_states`` the CV sums over, and its ``type_map`` supplies metatomic's atomic types.
    ``manifest:`` records both files' SHA-256, the partition and the torch versions.
    """
    from .cv import build_entropy_cv, export_torchscript
    if cfg.get("kind") == "floored_kl":
        return _export_floored_kl(cfg, path)
    for key in ("checkpoint", "symbol", "n_states", "out"):
        if cfg.get(key) is None:
            raise SystemExit(f"export-cv config must specify {key!r}")
    ckpt = _export_checkpoint(cfg)
    kind = cfg.get("kind", "softmax_entropy")
    if kind != "softmax_entropy":
        raise SystemExit(f"export-cv kind {kind!r} is not supported "
                         f"('softmax_entropy' or 'floored_kl')")
    n_states = int(cfg["n_states"])
    spec = _named_spec(cfg, path)
    partition = None
    if spec is not None and spec.phase_partition:
        partition = {k: list(v) for k, v in spec.phase_partition.items()}
        covered = sorted(st for v in partition.values() for st in v)
        if covered != list(range(n_states)):
            raise SystemExit(
                f"export-cv: n_states {n_states} but system.yaml's phase_partition "
                f"{partition} covers states {covered}; the CV sums over all states, so "
                f"the two must be the same set 0..n_states-1")
    if not ckpt.is_file():
        raise _missing_checkpoint(cfg, ckpt)
    cv = build_entropy_cv(ckpt, symbol=cfg["symbol"], n_states=n_states)
    cutoff = _cutoff_record(ckpt)
    fmt = cfg.get("format", "torchscript")
    if fmt == "metatomic":
        from .cv.export import export_metatomic
        types = cfg.get("atomic_types")
        if types is None and spec is not None and spec.type_map:
            types = sorted(set(spec.type_map.values()))
        if types is None:
            raise SystemExit("export-cv format metatomic needs atomic_types "
                             "(or a system: whose type_map gives them)")
        out = export_metatomic(cv, cfg["out"], atomic_types=list(types),
                               name=cfg.get("name", "entrovamp-cv"),
                               description=cfg.get("description", ""))
    elif fmt == "torchscript":
        out = export_torchscript(cv, cfg["out"])
    else:
        raise SystemExit(f"export-cv format must be torchscript or metatomic, got {fmt!r}")
    if cfg.get("manifest"):
        import torch

        try:
            from importlib.metadata import version
            mta = version("metatomic-torch")
        except Exception:                               # pragma: no cover - env dependent
            mta = None
        manifest = {
            "kind": kind, "format": fmt, "symbol": cfg["symbol"], "n_states": n_states,
            "checkpoint": str(cfg["checkpoint"]), "checkpoint_sha256": _sha256(ckpt),
            "out": str(cfg["out"]), "out_sha256": _sha256(Path(out)),
            "phase_partition": partition,
            "system": None if spec is None else spec.name,
            "torch": torch.__version__, "metatomic_torch": mta, **cutoff,
        }
        if cfg.get("run") is not None:
            manifest["run"] = str(cfg["run"])
        mpath = Path(cfg["manifest"])
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return str(out)


def _cutoff_record(ckpt: Path) -> dict:
    """``{'smooth_cutoff', 'max_radius'}`` of a GNN checkpoint's encoder, with one stderr line
    when the cutoff is hard (the CV then jumps when a neighbour crosses ``max_radius``)."""
    import torch

    hp = torch.load(ckpt, map_location="cpu", weights_only=False).get("hyper_parameters") or {}
    get = hp.get("get") or {}
    rec = {"smooth_cutoff": bool(get.get("smooth_cutoff", False)),
           "max_radius": float(get.get("max_radius", 5.0))}
    if not rec["smooth_cutoff"]:
        print(f"export-cv: note: this model has a HARD radial cutoff (get.smooth_cutoff "
              f"false, max_radius {rec['max_radius']:g}): the CV is discontinuous where a "
              f"neighbour crosses max_radius. Train a new biasing model with "
              f"model.get.smooth_cutoff: true (docs/joint_model.md).", file=sys.stderr)
    return rec


def _sha256(p: Path) -> str:
    """The package's one file hash (:func:`entrovamp.es.cv_replay.sha256`)."""
    from .es.cv_replay import sha256
    return sha256(p)


def _export_floored_kl(cfg: dict, path: Path | None = None) -> str:
    """``kind: floored_kl``: one class CV per reference phase, from a joint checkpoint.

    ``q_ref`` is measured on the held-out tail (the checkpoint's own split) of each reference
    phase's joint-npz block; the spec's partition must equal the one the checkpoint records.
    ``anchor_frames`` > 0 also measures the basin anchors a deck is built from. ``bake:
    recorded`` bakes ``q_ref_recorded`` (still measuring, ``q_ref_max_rel_dev``) to reproduce a
    campaign's CV bit for bit; ``bake: measured`` is the default. ``features:`` instead of a
    checkpoint: :func:`_export_floored_kl_features`.

    Run on CPU: ``q_ref`` goes through the float32 encoder, whose forward differs between CPU
    and GPU at ~1e-6 relative, so another device measures a different, equally valid constant.
    The manifest's SHA-256 of the .pt is provenance, not a check (TorchScript bytes differ
    from run to run).
    """
    if cfg.get("features") is not None:
        return _export_floored_kl_features(cfg, path)
    import math

    import numpy as np
    import torch

    from .cv import export_torchscript
    from .cv.floored_kl import (_checkpoint_classes, anchor_logits, basin_anchors,
                                build_floored_kl_cv, build_log_q_eps, measure_q_ref)
    from .cv.wrappers import load_encoder_logits
    from .paths import resolve
    for key in ("checkpoint", "symbol", "npz_path", "references", "eps", "out_dir"):
        if cfg.get(key) is None:
            raise SystemExit(f"export-cv kind floored_kl must specify {key!r}")
    ckpt = _export_checkpoint(cfg)           # run: + file name, or a data-root path
    spec = _named_spec(cfg, path)
    if spec is None or not spec.blocks or not spec.phase_partition:
        raise SystemExit("export-cv kind floored_kl needs a system: whose blocks and "
                         "phase_partition name each reference's states and npz block")
    npz = resolve(cfg["npz_path"])
    if not ckpt.is_file():
        raise _missing_checkpoint(cfg, ckpt)
    if not npz.is_file():
        raise SystemExit(f"export-cv: npz_path not found: {npz} (relative to the data root)")
    # the recorded classes in block order must be system.yaml's (not mere membership)
    classes = _checkpoint_classes(ckpt)
    if classes is None:
        raise SystemExit(
            "export-cv: the checkpoint records no class partition (neither the fork's "
            "state_partition nor loss.phase_partition), so system.yaml's "
            "phase_partition cannot be verified against the one it was trained with")
    if spec.partition_list() != classes:
        raise SystemExit(
            f"export-cv: system.yaml's phase_partition in block order "
            f"{[b.phase for b in spec.blocks]} is {spec.partition_list()}, but the "
            f"checkpoint was trained with classes {classes}; every CV would be floored "
            f"on another phase's states")
    hp = torch.load(ckpt, map_location="cpu", weights_only=False).get("hyper_parameters", {})
    cutoff = _cutoff_record(ckpt)
    trained = hp.get("data") or {}
    split = {}
    for key in ("val_frac", "test_frac"):
        if (key in trained and cfg.get(key) is not None
                and float(cfg[key]) != float(trained[key])):
            raise SystemExit(f"export-cv: {key} {cfg[key]} but the checkpoint was trained "
                             f"with {trained[key]}; q_ref must be measured on held-out frames")
        if key not in trained and cfg.get(key) is None:
            raise SystemExit(f"export-cv: the checkpoint records no data.{key}; state it")
        split[key] = float(trained.get(key, cfg.get(key)))
    device = cfg.get("device", "cpu")
    batch = int(cfg.get("batch_size", 64))
    fmt = cfg.get("format", "torchscript")
    block_of = {b.phase: b.npz_block for b in spec.blocks}
    refs = list(cfg["references"])
    unknown = [ph for ph in refs if ph not in spec.phase_partition]
    if unknown:
        raise SystemExit(f"export-cv: references {unknown} are not in system.yaml's "
                         f"phase_partition {sorted(spec.phase_partition)}")

    bake, recorded = _bake_choice(cfg, refs)
    enc = load_encoder_logits(ckpt, symbol=cfg["symbol"], device=device)   # float32
    k = int(enc.head.num_states_per_element[cfg["symbol"]])
    covered = sorted(s for v in spec.phase_partition.values() for s in v)
    if covered != list(range(k)):
        raise SystemExit(f"export-cv: phase_partition covers states {covered}, the "
                         f"{cfg['symbol']} head has K = {k}")
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    models, qrefs, log_q = {}, {}, {}
    for ph in refs:
        eps = float(cfg["eps"][ph])
        ref_states = list(spec.phase_partition[ph])
        m = measure_q_ref(enc, npz, block_of[ph], split["val_frac"], split["test_frac"],
                          target_frames=int(cfg.get("q_ref_target_frames", 2000)),
                          batch_size=batch, device=device)
        baked = (np.asarray(recorded[ph], dtype=np.float64) if bake == "recorded"
                 else m["q_ref"])
        cv = build_floored_kl_cv(ckpt, symbol=cfg["symbol"], ref_states=ref_states,
                                 q_ref=baked, eps=eps, device=device)
        log_q[ph] = build_log_q_eps(torch.as_tensor(baked, dtype=torch.float64),
                                    torch.tensor(ref_states), eps)
        if fmt == "torchscript":
            out = export_torchscript(cv, out_dir / f"cv_{ph}.torchscript.pt")
        elif fmt == "metatomic":
            from .cv.export import export_metatomic
            types = cfg.get("atomic_types") or sorted(set(spec.type_map.values()))
            out = export_metatomic(
                cv, out_dir / f"cv_{ph}.pt", atomic_types=list(types),
                name=f"entrovamp-floored-kl-{ph}",
                description=(f"floored-KL class CV, reference {ph} = states "
                             f"{ref_states}, eps {eps:g}, ceiling -log(eps) = "
                             f"{-math.log(eps):.10f} nats; valid only on the "
                             f"checkpoint's registered supercell"))
        else:
            raise SystemExit(f"export-cv format must be torchscript or metatomic, got {fmt!r}")
        qrefs[ph] = {kk: (v.tolist() if isinstance(v, np.ndarray) else v)
                     for kk, v in m.items()}
        if ph in recorded:
            rec = np.asarray(recorded[ph], dtype=np.float64)
            if rec.shape != m["q_ref"].shape:
                raise SystemExit(f"export-cv: q_ref_recorded[{ph}] has {rec.size} "
                                 f"entries, the head has K = {k}")
            qrefs[ph]["q_ref_max_rel_dev"] = float(np.max(np.abs(m["q_ref"] - rec) / rec))
        models[ph] = {"out": str(out), "sha256": _sha256(Path(out)), "eps": eps,
                      "ceiling": -math.log(eps), "ref_states": ref_states,
                      "q_ref_baked": bake, "q_ref": np.asarray(baked).tolist()}
        print(f"  cv_{ph}: q_ref on block {m['block']} ({m['route']}, {m['n_frames']} "
              f"frames, tail {m['test_slice']}), eps {eps:g}", file=sys.stderr)

    anchors = {}
    n_anchor = int(cfg.get("anchor_frames", 0))
    if n_anchor > 0:
        for ph in refs:
            sub = anchor_logits(enc, npz, block_of[ph], n_frames=n_anchor,
                                batch_size=batch, device=device)
            row = basin_anchors(sub["logits"], {f"s_{c}": log_q[c] for c in refs})
            anchors[ph] = {"block": sub["block"], "route": sub["route"],
                           "n_frames": sub["n_frames"], "stride": sub["stride"],
                           "frames_covered": sub["frames_covered"],
                           "n_total_in_block": sub["n_total_in_block"], **row}
            print(f"  anchors {ph}: " + "  ".join(
                f"{c}={v['mean']:.4f}+-{v['sd']:.4f}" for c, v in row.items()),
                file=sys.stderr)
    if cfg.get("manifest"):
        try:
            from importlib.metadata import version
            mta = version("metatomic-torch")
        except Exception:                               # pragma: no cover - env dependent
            mta = None
        manifest = {
            "kind": "floored_kl", "format": fmt, "symbol": cfg["symbol"], "n_states": k,
            "checkpoint": str(cfg["checkpoint"]), "checkpoint_sha256": _sha256(ckpt),
            "npz_path": str(cfg["npz_path"]), "split": split, "device": device,
            "bake": bake,
            "phase_partition": {kk: list(v) for kk, v in spec.phase_partition.items()},
            "system": spec.name, "models": models, "q_ref": qrefs, "anchors": anchors,
            "torch": torch.__version__, "metatomic_torch": mta, **cutoff,
        }
        if cfg.get("run") is not None:
            manifest["run"] = str(cfg["run"])
        mpath = Path(cfg["manifest"])
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return "\n".join(m["out"] for m in models.values())


def _bake_choice(cfg: dict, refs: list) -> tuple[str, dict]:
    """(bake, q_ref_recorded) of a floored-KL export config, checked."""
    bake = cfg.get("bake", "measured")
    if bake not in ("measured", "recorded"):
        raise SystemExit(f"export-cv: bake must be 'measured' or 'recorded', got {bake!r}")
    recorded = cfg.get("q_ref_recorded") or {}
    if bake == "recorded" and sorted(recorded) != sorted(refs):
        raise SystemExit(f"export-cv: bake: recorded needs q_ref_recorded for every "
                         f"reference {refs}, got {sorted(recorded)}")
    return bake, recorded


def _export_floored_kl_features(cfg: dict, path: Path | None = None) -> str:
    """``kind: floored_kl`` on precomputed per-atom features, as :func:`_export_floored_kl`.

    ``features: {subset: <system>/<folder>, head_run: <system>/<run>, head: <file>}``: the head
    ``models/<file>`` of run folder ``head_run`` and a folder of ``block{b}_<symbol>.npy``, both
    under the run root. The head runs in float64. Writes ``out_dir/cv_params.pt``, ``{phase:
    log q^eps (K,) float64}``, and the manifest.
    """
    import math

    import numpy as np
    import torch

    from .cv.floored_kl import (FeatureStore, FeatureStoreError, anchor_logits_features,
                                basin_anchors, build_log_q_eps, measure_q_ref_features)
    from .models.feature_head import load_feature_head, read_feature_head
    from .paths import resolve_run
    from .runs import MODELS
    for key in ("symbol", "references", "eps", "out_dir"):
        if cfg.get(key) is None:
            raise SystemExit(f"export-cv kind floored_kl must specify {key!r}")
    for key in ("checkpoint", "run", "npz_path"):
        if cfg.get(key) is not None:
            raise SystemExit(f"export-cv: features: names the head and its inputs; "
                             f"{key!r} would be a second answer, remove it")
    feat = dict(cfg["features"])
    for key in ("subset", "head_run", "head"):
        if feat.get(key) is None:
            raise SystemExit(f"export-cv: features must specify {key!r}")
    name = str(feat["head"])
    if "/" in name or "\\" in name:
        raise SystemExit(f"export-cv: features.head is a file name in the run folder's "
                         f"{MODELS}/, got the path {name!r}")
    head_path = resolve_run(feat["head_run"]) / MODELS / name
    subset = resolve_run(feat["subset"])
    if not head_path.is_file():
        raise SystemExit(f"export-cv: feature head not found: {head_path} (head_run: "
                         f"{feat['head_run']!r}; link the run folder with the "
                         f"experiment's run/01_fetch.sh, or scripts/link_run.py)")
    if not subset.is_dir():
        raise SystemExit(f"export-cv: feature folder not found: {subset} (subset: "
                         f"{feat['subset']!r}; link the folder of feature rows there)")
    spec = _named_spec(cfg, path)
    if spec is None or not spec.blocks or not spec.phase_partition:
        raise SystemExit("export-cv kind floored_kl needs a system: whose blocks and "
                         "phase_partition name each reference's states and npz block")
    try:
        raw = read_feature_head(head_path)
    except ValueError as exc:
        _traceback_if_asked()
        raise SystemExit(f"export-cv: {exc}") from None
    classes = raw["classes"]
    if classes is None:
        raise SystemExit("export-cv: the feature head records no class partition, so "
                         "system.yaml's phase_partition cannot be verified against it")
    if spec.partition_list() != classes:
        raise SystemExit(
            f"export-cv: system.yaml's phase_partition in block order "
            f"{[b.phase for b in spec.blocks]} is {spec.partition_list()}, but the head "
            f"was trained with classes {classes}; every CV would be floored on another "
            f"phase's states")
    trained = raw["data"]
    split = {}
    for key in ("val_frac", "test_frac"):
        if (key in trained and cfg.get(key) is not None
                and float(cfg[key]) != float(trained[key])):
            raise SystemExit(f"export-cv: {key} {cfg[key]} but the head was trained "
                             f"with {trained[key]}; q_ref must be measured on held-out frames")
        if key not in trained and cfg.get(key) is None:
            raise SystemExit(f"export-cv: the head records no config.data.{key}; state it")
        split[key] = float(trained.get(key, cfg.get(key)))
    head = load_feature_head(head_path)
    k = int(head.K)
    covered = sorted(s for v in spec.phase_partition.values() for s in v)
    if covered != list(range(k)):
        raise SystemExit(f"export-cv: phase_partition covers states {covered}, the "
                         f"feature head has K = {k}")
    refs = list(cfg["references"])
    unknown = [ph for ph in refs if ph not in spec.phase_partition]
    if unknown:
        raise SystemExit(f"export-cv: references {unknown} are not in system.yaml's "
                         f"phase_partition {sorted(spec.phase_partition)}")
    bake, recorded = _bake_choice(cfg, refs)
    device = cfg.get("device", "cpu")
    batch = int(cfg.get("batch_size", 64))
    block_of = {b.phase: b.npz_block for b in spec.blocks}
    for ph in refs:
        if ph not in (cfg["eps"] or {}):
            raise SystemExit(f"export-cv: eps has no entry for reference {ph!r}")
        if ph not in block_of:
            raise SystemExit(f"export-cv: system.yaml's blocks name no block for {ph!r}")
    try:
        store = FeatureStore(subset, cfg["symbol"])
    except ValueError as exc:
        _traceback_if_asked()
        raise SystemExit(f"export-cv: {exc}") from None
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    models, qrefs, log_q = {}, {}, {}
    try:
        for ph in refs:
            eps = float(cfg["eps"][ph])
            ref_states = list(spec.phase_partition[ph])
            m = measure_q_ref_features(
                head, store, block_of[ph], split["val_frac"], split["test_frac"],
                target_frames=int(cfg.get("q_ref_target_frames", 2000)),
                batch_size=batch, device=device)
            baked = (np.asarray(recorded[ph], dtype=np.float64) if bake == "recorded"
                     else m["q_ref"])
            if baked.shape != (k,):
                raise SystemExit(f"export-cv: q_ref_recorded[{ph}] has {baked.size} "
                                 f"entries, the head has K = {k}")
            log_q[ph] = build_log_q_eps(torch.as_tensor(baked, dtype=torch.float64),
                                        torch.tensor(ref_states), eps)
            qrefs[ph] = {kk: (v.tolist() if isinstance(v, np.ndarray) else v)
                         for kk, v in m.items()}
            if ph in recorded:
                rec = np.asarray(recorded[ph], dtype=np.float64)
                qrefs[ph]["q_ref_max_rel_dev"] = float(np.max(np.abs(m["q_ref"] - rec) / rec))
            models[ph] = {"key": ph, "eps": eps, "ceiling": -math.log(eps),
                          "ref_states": ref_states, "q_ref_baked": bake,
                          "q_ref": np.asarray(baked).tolist(),
                          "log_q_eps": log_q[ph].tolist()}
            print(f"  s_{ph}: q_ref on block {m['block']} (features, {m['n_frames']} "
                  f"frames, tail {m['test_slice']}), eps {eps:g}", file=sys.stderr)
        anchors = {}
        n_anchor = int(cfg.get("anchor_frames", 0))
        for ph in (refs if n_anchor > 0 else []):
            sub = anchor_logits_features(head, store, block_of[ph], n_frames=n_anchor,
                                         batch_size=batch, device=device)
            row = basin_anchors(sub["logits"], {f"s_{c}": log_q[c] for c in refs})
            anchors[ph] = {"block": sub["block"], "route": sub["route"],
                           "n_frames": sub["n_frames"], "stride": sub["stride"],
                           "frames_covered": sub["frames_covered"],
                           "n_total_in_block": sub["n_total_in_block"], **row}
            print(f"  anchors {ph}: " + "  ".join(
                f"{c}={v['mean']:.4f}+-{v['sd']:.4f}" for c, v in row.items()),
                file=sys.stderr)
    except FeatureStoreError as exc:             # a frame the subset does not hold
        _traceback_if_asked()
        raise SystemExit(f"export-cv: {exc.args[0]}") from exc
    except (FileNotFoundError, ValueError) as exc:   # a block file, its rows or index
        _traceback_if_asked()
        raise SystemExit(f"export-cv: feature store {subset}: {exc}") from exc
    out = out_dir / "cv_params.pt"
    torch.save({ph: log_q[ph].clone() for ph in refs}, out)
    sha = _sha256(out)
    for ph in refs:
        models[ph].update(out=str(out), sha256=sha)
    if cfg.get("manifest"):
        index = subset / "index.json"
        manifest = {
            "kind": "floored_kl", "format": "features", "symbol": cfg["symbol"],
            "n_states": k,
            "features": {"subset": str(feat["subset"]), "head_run": str(feat["head_run"]),
                         "head": name, "head_sha256": _sha256(head_path),
                         "subset_index_sha256": (_sha256(index) if index.is_file()
                                                 else None)},
            "split": split, "device": device, "bake": bake,
            "phase_partition": {kk: list(v) for kk, v in spec.phase_partition.items()},
            "system": spec.name, "models": models, "q_ref": qrefs, "anchors": anchors,
            "torch": torch.__version__,
        }
        mpath = Path(cfg["manifest"])
        mpath.parent.mkdir(parents=True, exist_ok=True)
        mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return str(out)


def _plumed(cfg: dict, path: Path | None = None) -> str:
    from .cv import write_plumed
    if cfg.get("out") is None:
        raise SystemExit("plumed config must specify 'out'")
    try:
        return str(write_plumed(cfg, cfg["out"]))
    except (ConfigKeyError, ValueError) as exc:
        _traceback_if_asked()
        raise SystemExit(f"entrovamp plumed: {exc}") from exc


def _deck(cfg: dict, path: Path | None = None) -> str:
    """A PLUMED deck from a deck config: the ``write_plumed`` spec under ``plumed:``, nothing
    defaulted from the system spec. ``kind: path`` writes a path-CV deck whose numbers
    :func:`_path_deck` computes from basin anchors."""
    from .cv import write_plumed, write_plumed_path
    for key in ("plumed", "out"):
        if cfg.get(key) is None:
            raise SystemExit(f"deck config must specify {key!r}")
    if not isinstance(cfg["plumed"], dict):
        raise SystemExit("deck config's 'plumed' must be a mapping (the write_plumed spec)")
    kind = cfg.get("kind", "metad")
    if kind not in ("metad", "path"):
        raise SystemExit(f"deck kind must be one of ['metad', 'path'], got {kind!r}")
    try:
        if kind == "path":
            spec, _cal = _path_deck(cfg, path)
            return str(write_plumed_path(spec, cfg["out"]))
        return str(write_plumed(dict(cfg["plumed"]), cfg["out"]))
    except (ConfigKeyError, ValueError) as exc:
        _traceback_if_asked()
        raise SystemExit(f"deck: {exc}") from exc


#: The numbers of a path deck that :func:`entrovamp.cv.path.recalibrate` computes; a path
#: deck config that states one is refused.
_PATH_COMPUTED = (("path", "coefficients"), ("path", "parameters"),
                  ("perp", "coefficients"), ("perp", "parameters"), ("walls", "kappa"),
                  ("sigma",), ("box",))
#: What a path deck's ``plumed:`` must state (the rest of the deck is write_plumed_path's).
_PATH_STATED = (("cvs",), ("temperature",), ("walls", "half_width"), ("path", "label"),
                ("perp", "label"))


def _path_deck(cfg: dict, path: Path | None = None) -> tuple[dict, dict]:
    """(the :func:`~entrovamp.cv.write_plumed_path` spec, the
    :class:`~entrovamp.cv.path.PathCalibration` it was filled from) for a ``kind: path`` deck.

    The config states the inputs: ``export`` (relative to this config; its ``eps`` give the CV
    ceilings), ``anchors`` (``{source: recorded}`` or ``{source: measured, manifest: <path>}``),
    ``ends``, ``kappa_rule`` and the deck settings under ``plumed``. Computed: the COMBINE
    coefficients, SIGMA, the walls' KAPPA and the CV box.
    """
    import copy
    import math

    from .constants import KB_EV
    from .cv.path import recalibrate
    for key in ("export", "anchors", "ends", "kappa_rule"):
        if cfg.get(key) is None:
            raise SystemExit(f"deck kind path must specify {key!r} (the path numbers are "
                             f"computed from the anchors, not copied)")
    plumed = cfg["plumed"]
    for keys in _PATH_STATED:
        node = plumed
        for k in keys:
            node = node.get(k) if isinstance(node, dict) else None
        if node is None:
            raise SystemExit(f"deck kind path must state plumed.{'.'.join(keys)}")
    for keys in _PATH_COMPUTED:
        node = plumed
        for k in keys[:-1]:
            node = node.get(k) if isinstance(node, dict) else None
        if isinstance(node, dict) and keys[-1] in node:
            raise SystemExit(f"deck kind path computes plumed.{'.'.join(keys)}; remove it "
                             f"from the config")
    export_path = Path(cfg["export"])
    if not export_path.is_absolute() and path is not None:
        export_path = Path(path).resolve().parent / export_path
    if not export_path.is_file():
        raise SystemExit(f"deck: export config not found: {export_path}")
    export = yaml.safe_load(export_path.read_text())
    eps = {ph: float(e) for ph, e in (export.get("eps") or {}).items()}
    ceilings = {f"s_{ph}": -math.log(e) for ph, e in eps.items()}

    anchors = dict(cfg["anchors"])
    source = anchors.get("source")
    if source == "recorded":
        rows = export.get("anchors_recorded")
        if not rows:
            raise SystemExit(f"deck: anchors source recorded, but {export_path.name} has "
                             f"no anchors_recorded")
    elif source == "measured":
        if not anchors.get("manifest"):
            raise SystemExit("deck: anchors source measured needs manifest: <the export's "
                             "manifest>")
        mpath = Path(anchors["manifest"])
        if not mpath.is_file():
            raise SystemExit(f"deck: export manifest not found: {mpath} (run the export "
                             f"with anchor_frames > 0 first)")
        manifest = json.loads(mpath.read_text())
        rows = manifest.get("anchors")
        if not rows:
            raise SystemExit(f"deck: {mpath} records no anchors (anchor_frames was 0)")
        for ph, model in (manifest.get("models") or {}).items():
            if ph in eps and float(model["eps"]) != eps[ph]:
                raise SystemExit(f"deck: {mpath} was exported with eps {model['eps']} for "
                                 f"{ph}, {export_path.name} states {eps[ph]}")
    else:
        raise SystemExit(f"deck: anchors source must be 'recorded' or 'measured', got "
                         f"{source!r}")
    means = {ph: {cv: v["mean"] for cv, v in row.items() if isinstance(v, dict) and "mean" in v}
             for ph, row in rows.items()}
    sds = {ph: {cv: v["sd"] for cv, v in row.items() if isinstance(v, dict) and "sd" in v}
           for ph, row in rows.items()}
    cvs = list(plumed["cvs"])
    if len(cvs) != 2:
        raise SystemExit(f"deck kind path combines exactly two CVs, got {len(cvs)}")
    for cv in cvs:
        require_keys(cv, ("label", "model"), "deck config: a plumed.cvs entry")
    x, y = (str(cv["label"]) for cv in cvs)
    for cv in (x, y):
        if cv not in ceilings:
            raise SystemExit(f"deck: CV {cv!r} has no eps in {export_path.name} (have "
                             f"{sorted(ceilings)})")
    ends = list(cfg["ends"])
    if len(ends) != 2:
        raise SystemExit(f"deck: ends must be [start, end], got {ends}")
    rule = dict(require_keys(cfg["kappa_rule"], ("overshoot", "round_to"),
                             "deck config: kappa_rule"))
    try:
        cal = recalibrate(means, sds, ceilings, start=ends[0], end=ends[1], x=x, y=y,
                          half_width=plumed["walls"]["half_width"],
                          temperature=plumed["temperature"], kB=KB_EV,
                          overshoot=rule["overshoot"], kappa_round=rule["round_to"])
    except (ConfigKeyError, ValueError) as exc:
        _traceback_if_asked()
        raise SystemExit(f"deck: path recalibration: {exc}") from exc
    spec = copy.deepcopy(plumed)
    spec["path"].update(coefficients=cal["combine_path"]["COEFFICIENTS"],
                        parameters=cal["combine_path"]["PARAMETERS"])
    spec["perp"].update(coefficients=cal["combine_perp"]["COEFFICIENTS"])
    spec["walls"].update(kappa=cal["kappa"])
    spec["sigma"] = cal["sigma_path"]
    spec["box"] = [ceilings[x], ceilings[y]]
    where = (f"{export_path.name} anchors_recorded" if source == "recorded"
             else str(cfg["anchors"]["manifest"]))
    spec["header"] = list(spec.get("header", [])) + [
        f"path numbers computed by entrovamp.cv.path.recalibrate from the {source} "
        f"anchors ({where}): kappa_from_rule {cal['kappa_from_rule']:.6f} -> {cal['kappa']:g}"]
    return spec, cal


_HANDLERS = {"train": _train, "encode": _encode, "entropy": _entropy,
             "diagnose": _diagnose, "svib": _svib,
             "export-cv": _export_cv, "plumed": _plumed, "deck": _deck}


def _conf_thresh_arg(raw: str) -> float:
    """``--conf-thresh``: a float in [0, 1), refused by argparse with the reason."""
    from .states.transition import check_conf_thresh
    try:
        return check_conf_thresh(float(raw))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            str(exc) if "conf_thresh" in str(exc) else
            f"conf_thresh must be a number in [0, 1), got {raw!r}") from None


#: What ``entrovamp --help`` says first: what the tool does and where to start.
_DESCRIPTION = """\
Configurational and vibrational entropy from MD trajectories: per-atom states
learned by a graph VAMPnet, their entropy, and S_vib from the velocities.

Each subcommand reads one YAML config (-c); `entrovamp <subcommand> --help`
says what it does, what it writes and which committed config to start from.
The entropy pipeline, in order:  train -> encode -> entropy -> diagnose.
svib stands apart and also runs with no config, straight on LAMMPS dumps:
  entrovamp svib md.dump -T 300 --dt-fs 10 --type-map 1:Si,2:O --out svib.json

To start: experiments/quickstart/ runs the whole pipeline on a bundled
trajectory on CPU; docs/experiments/quickstart.md, "Your own trajectory", lists
the lines to change for your own."""

_EPILOG = """\
paths: a relative path a config READS (a dump, a checkpoint, an encode cache)
is under the data root ($ENTROVAMP_DATA, else the data_root of the nearest
data_roots.yaml at or above the working directory, else data/tiny in a source
checkout, the working directory in an installed package); a relative
path it WRITES (out, checkpoint_dir) is under the working directory; `system:`
is relative to the config file. encode is the exception: its checkpoint is relative to the
working directory. entropy, diagnose and svib also read the experiment's
system.yaml (the config's `system:`, else ../system.yaml beside configs/).

--set KEY=VALUE overrides one config entry (dotted key, YAML value), e.g.
--set training.max_epochs=2. A key not already in the config file is applied
with a warning on stderr, unless it is listed for this subcommand in
entrovamp.cli.READ_WHEN_ABSENT (the keys its driver reads when the config
leaves them out, such as m for entropy, kind for svib or loss.ce_eps for
train): check its spelling, since a key the subcommand does not read changes
nothing.

A refusal (a config value out of range, a required key absent or null, a
missing file) is one line, without a traceback. When the line comes from an
exception of the library (a ValueError or KeyError, a missing file),
ENTROVAMP_TRACEBACK=1 in the environment raises that exception instead, with
its traceback."""

#: Per subcommand: (the one line in `entrovamp --help`, the description of
#: `entrovamp <subcommand> --help`). Each names a committed config to start from.
_SUBCOMMAND_HELP = {
    "train": (
        "train a graph VAMPnet on a trajectory's positions (no velocities needed)",
        "Train a graph VAMPnet: per-atom states of each element, from a trajectory "
        "at a lag. The config names the system.yaml (type map, the phase's files), "
        "data.lag in frames, model.num_states_per_element (K per element), the "
        "model and the training settings (training.accelerator: cpu or gpu). Writes "
        "a run folder <checkpoint_dir>/<task_name>_K..._lag..._seed..._<time>/ "
        "(models/*.ckpt, training_config.yaml, train.log) and prints the selected "
        "checkpoint's path as its last line. Example: "
        "experiments/quickstart/configs/train.yaml (CPU), as run by "
        "experiments/quickstart/run/01_train.sh, which links the dump it reads."),
    "encode": (
        "trajectory + checkpoint -> per-atom state probabilities",
        "Encode a trajectory with a trained checkpoint: the state probabilities of "
        "every atom in every frame. With no out_dir it writes "
        "<run>/encode_cache/encode_<key>.npz beside the checkpoint's models/ (and "
        "creates <run>/entropy/ and <run>/diagnose/, where entropy and diagnose then "
        "write), and prints the npz's path. Its data.type_map must be the training's "
        "(encode does not read system.yaml); device: cpu or cuda. Its checkpoint is "
        "relative to the working directory, not the data root. Example: "
        "experiments/quickstart/configs/encode.yaml, as run by "
        "experiments/quickstart/run/02_encode.sh, which sets its checkpoint."),
    "entropy": (
        "encode cache -> S_config of one element (S_pool, S_atom, S_loc)",
        "The configurational entropy of one element from an encode cache (run_dir): "
        "S_pool >= S_atom >= S_loc, the sieve picking S_atom or S_loc at m (the "
        "config's m, else system.yaml's first_shell_cn), in J/(K mol) of that "
        "element. Prints the report as JSON and writes it to out:, else to the run "
        "folder's entropy/entropy_<element>.json. Example: "
        "experiments/quickstart/configs/entropy.yaml, as run by "
        "experiments/quickstart/run/03_entropy.sh, which sets its run_dir."),
    "diagnose": (
        "are the learned states usable? the verdict, a log and figures",
        "Are the learned states usable? Checks over-splitting and the spectral gap "
        "(with a lag_scan block), the confidence and, where switched on, own motion; "
        "lists rare states as information. Prints the verdict; writes "
        "diagnosis.json, diagnosis.log and figures to diagnose_out: if set, else to "
        "the run folder's diagnose/; with the trajectory named (traj_file) it also "
        "gives the entropy of the same labels, reusing the run folder's report. "
        "The checks and the figures: docs/contract.md, \"`diagnose`\". Example: "
        "experiments/quickstart/configs/diagnose.yaml, as run by "
        "experiments/quickstart/run/04_diagnose.sh, which sets its run_dir."),
    "export-cv": (
        "checkpoint -> a PLUMED collective variable (TorchScript or metatomic)",
        "Export a trained model as a collective variable for PLUMED: the softmax "
        "entropy of one element's states, or floored-KL class CVs (kind: "
        "floored_kl), as TorchScript or metatomic (format:). Example: "
        "experiments/es_agi/configs/export.yaml (floored_kl), as run by "
        "experiments/es_agi/run/03_export.sh, which needs the joint dataset (not released)."),
    "plumed": (
        "write a PLUMED metadynamics deck from a write_plumed spec",
        "Write a PLUMED metadynamics deck (METAD on an exported CV): the config IS "
        "the write_plumed spec, with out:. Example: the plumed: block of "
        "experiments/es_agi/configs/deck_halpha.yaml, with an out: beside it; "
        "entrovamp deck -c that file writes the same deck from the file as it is."),
    "deck": (
        "write a PLUMED deck: METAD, or a path CV (kind: path)",
        "Write a PLUMED deck from an experiment's deck config: the write_plumed spec "
        "under plumed:, beside out: and system:. kind: path computes the path CV's "
        "numbers from basin anchors; out: is relative to the working directory. "
        "Examples: experiments/es_agi/configs/deck_halpha.yaml (metad), "
        "experiments/es_agi/configs/deck_path_hcp.yaml (path), run from "
        "experiments/es_agi/ (entrovamp deck -c configs/deck_halpha.yaml), which "
        "writes its _deck/ there."),
}


def main(argv: list[str] | None = None) -> int:
    from .states.transition import CONF_THRESH
    parser = argparse.ArgumentParser(prog="entrovamp", description=_DESCRIPTION,
                                     epilog=_EPILOG,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    subs = parser.add_subparsers(dest="cmd", required=True, metavar="<subcommand>")
    for name in SUBCOMMANDS:
        if name == "svib":
            sp = subs.add_parser(
                name, help="velocities -> S_vib, classical and quantum (config or "
                           "straight from dumps)",
                usage="%(prog)s -c CONFIG [--kind K] [--quadrature Q] [--set KEY=VALUE]"
                      "\n       %(prog)s TRAJ [TRAJ ...] -T K --dt-fs FS "
                      "[--type-map T:EL,...] [options]",
                description="S_vib, F_vib and U_vib, classical and quantum, from one "
                            "velocity spectrum. Either from a config (-c), or straight "
                            "from LAMMPS dumps with velocities: e.g. entrovamp svib "
                            "md.dump -T 300 --dt-fs 10 --type-map 1:Si,2:O --out "
                            "svib.json. No GPU and no trained model needed. Example "
                            "config: experiments/quickstart/configs/svib_hcp.yaml, run "
                            "from experiments/quickstart/ with ENTROVAMP_DATA=_work/data "
                            "(where its run/01_train.sh links the dump).")
            # not required: TRAJ files are the other way in (checked in main)
            sp.add_argument("-c", "--config", default=None,
                            help="an svib config; with segment_frames the record is "
                                 "streamed, without it loaded (see --segment-frames)")
        else:
            short, long = _SUBCOMMAND_HELP[name]
            sp = subs.add_parser(name, help=short, description=long)
            # diagnose has a second way in, --figures-only DIAGNOSIS_JSON (checked in main)
            sp.add_argument("-c", "--config", required=name != "diagnose",
                            metavar="CONFIG",
                            help="the YAML config (the description names an example)")
        sp.add_argument("--set", dest="overrides", action="append", default=[],
                        metavar="KEY=VALUE",
                        help="override one config entry (dotted key, YAML value); "
                             "repeatable. A key not already in the config is applied "
                             "with a warning, unless it is listed for this "
                             "subcommand in entrovamp.cli.READ_WHEN_ABSENT: one the "
                             "subcommand does not read changes nothing")
        if name == "diagnose":
            sp.add_argument("--conf-thresh", dest="conf_thresh", type=_conf_thresh_arg,
                            default=None, metavar="X",
                            help=f"floor on the normalised softmax confidence c_norm = "
                                 f"(median max-probability on mobile atoms - 1/K) / "
                                 f"(1 - 1/K), in [0, 1), not on the raw median; below "
                                 f"it the run is not usable. Beats "
                                 f"the config's conf_thresh. Default {CONF_THRESH}; "
                                 f"0 switches the check off")
            sp.add_argument("--checkpoint", default=None, metavar="FILE",
                            help="the checkpoint the diagnosis is about; beats the "
                                 "config's checkpoint: and pick_best. Never looked for "
                                 "in the working directory: an absolute path as is; a "
                                 "bare file name (no /) in the run folder's models/, "
                                 "then the run folder; any other relative path "
                                 "(./x.ckpt, models/x.ckpt) under the data root, like "
                                 "run_dir")
            sp.add_argument("--no-figures", dest="no_figures", action="store_true",
                            help="write no figures beside the JSON (config key "
                                 "figures: false)")
            sp.add_argument("--no-entropy", dest="no_entropy", action="store_true",
                            help="do not compute (or reuse) the entropy; the state "
                                 "checks and figures only (config entropy: false)")
            sp.add_argument("--recompute-entropy", dest="recompute_entropy",
                            action="store_true",
                            help="compute the entropy again even when the run folder "
                                 "holds a report for the same labels file and "
                                 "cache_key, start, trajectory file names and frame "
                                 "count, report window, m and sieve settings (config "
                                 "entropy: recompute)")
            sp.add_argument("--figures-only", dest="figures_only", default=None,
                            metavar="DIAGNOSIS_JSON",
                            help="redraw the figures of an existing diagnosis beside it, "
                                 "without diagnosing again (no -c); every figure but "
                                 "the per-atom one needs only the JSON, that one the "
                                 "encode cache the JSON names")
    svib_parser = subs.choices["svib"]
    _add_svib_flags(svib_parser)
    args = parser.parse_args(argv)
    if args.cmd == "svib":
        # a config, or TRAJ files and flags: one source of settings each
        if args.config and args.traj:
            svib_parser.error("give -c CONFIG or TRAJ files, not both: the config is "
                              "the one source of settings when it is given")
        if args.config:
            given = [flag for dest, flag in _SVIB_TRAJ_FLAGS
                     if getattr(args, dest) is not None]
            if given:
                verb = "belongs" if len(given) == 1 else "belong"
                svib_parser.error(f"{', '.join(given)} {verb} to the trajectory mode "
                                  f"(TRAJ files); with -c, state the same settings in "
                                  f"the config (T_K, dt_fs, type_map, mass_amu, ...)")
        else:
            if not args.traj:
                svib_parser.error("give TRAJ files (LAMMPS dumps with vx vy vz) with -T "
                                  "and --dt-fs, or -c CONFIG")
            return _svib_trajectory(svib_parser, args)
    if args.cmd == "diagnose":
        if args.figures_only is not None:
            if (args.config or args.overrides or args.no_figures
                    or args.recompute_entropy or args.no_entropy
                    or args.conf_thresh is not None or args.checkpoint is not None):
                subs.choices["diagnose"].error(
                    "--figures-only redraws from the JSON alone: give it without -c, "
                    "--set, --conf-thresh, --checkpoint, --no-figures, --no-entropy or "
                    "--recompute-entropy")
            return _figures_only(args.figures_only)
        if args.no_entropy and args.recompute_entropy:
            subs.choices["diagnose"].error("--no-entropy and --recompute-entropy "
                                           "contradict each other")
        if not args.config:
            subs.choices["diagnose"].error("give -c CONFIG, or --figures-only "
                                           "DIAGNOSIS_JSON to redraw a diagnosis's figures")
    # the handlers take the config's path: `load_spec` finds system.yaml relative to it
    cfg = apply_overrides(load_config(args.config), args.overrides, args.cmd)
    if getattr(args, "conf_thresh", None) is not None:
        cfg["conf_thresh"] = args.conf_thresh          # the command line wins
    if getattr(args, "checkpoint", None) is not None:
        cfg["checkpoint"] = args.checkpoint
    if getattr(args, "no_figures", False):
        cfg["figures"] = False                          # the command line wins
    if getattr(args, "recompute_entropy", False):
        cfg["entropy"] = "recompute"
    if getattr(args, "no_entropy", False):
        cfg["entropy"] = False
    if args.cmd == "svib":
        print(_svib(cfg, Path(args.config), kind=args.kind, quadrature=args.quadrature))
        return 0
    print(_HANDLERS[args.cmd](cfg, Path(args.config)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
