"""The command line: every subcommand reachable, config errors reported clearly."""
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]


def _run(*args, cwd=None):
    """``python -m entrovamp.cli ARGS`` with ENTROVAMP_TRACEBACK unset, so a refusal is one line."""
    return subprocess.run([sys.executable, "-m", "entrovamp.cli", *args],
                          capture_output=True, text=True, cwd=cwd,
                          env={k: v for k, v in os.environ.items()
                               if k != "ENTROVAMP_TRACEBACK"})


def test_help_lists_every_subcommand():
    out = _run("--help")
    assert out.returncode == 0
    for sub in ("train", "encode", "entropy", "export-cv", "plumed", "deck"):
        assert sub in out.stdout


def test_no_baseline_subcommand():
    """The baselines' code is not part of this package: `sluschi` is not a subcommand."""
    from entrovamp import cli
    out = _run("--help")
    assert out.returncode == 0 and "sluschi" not in out.stdout
    r = _run("sluschi", "-c", "x.yaml")
    assert r.returncode == 2 and "invalid choice: 'sluschi'" in r.stderr, r.stderr
    assert "sluschi" not in cli.SUBCOMMANDS and "sluschi" not in cli.__doc__


def test_missing_config_is_reported_by_path():
    out = _run("entropy", "-c", "/nonexistent/config.yaml")
    assert out.returncode != 0
    assert "config not found" in (out.stderr + out.stdout)


def test_a_config_that_is_not_a_mapping_is_one_line(tmp_path):
    cfg = tmp_path / "list.yaml"
    cfg.write_text("- run_dir: x\n")
    out = _run("entropy", "-c", str(cfg))
    assert out.returncode != 0 and "Traceback" not in out.stderr, out.stderr
    assert "is not a mapping of keys (a list)" in out.stderr


@pytest.mark.parametrize("cmd", ["train", "encode", "entropy", "diagnose", "svib",
                                 "export-cv", "plumed", "deck"])
def test_a_yaml_syntax_error_is_one_line(tmp_path, cmd):
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("a: [1\n")
    out = _run(cmd, "-c", str(cfg))
    assert out.returncode == 1 and "Traceback" not in out.stderr, out.stderr
    assert out.stderr.strip() == (f"config {cfg} is not valid YAML: expected ',' or ']', but "
                                  f"got '<stream end>' (line 2, column 1)")


def test_a_yaml_syntax_error_keeps_its_traceback_on_request(tmp_path, monkeypatch):
    from entrovamp import cli
    cfg = tmp_path / "bad.yaml"
    cfg.write_text("a: [1\n")
    monkeypatch.setenv(cli.TRACEBACK_ENV, "1")
    with pytest.raises(yaml.YAMLError):
        cli.main(["entropy", "-c", str(cfg)])


def test_unknown_subcommand_fails():
    assert _run("bogus", "-c", "x.yaml").returncode != 0


def test_plumed_subcommand_writes_a_deck(tmp_path):
    cfg = tmp_path / "plumed.yaml"
    cfg.write_text(yaml.safe_dump({
        "model": "cv.pt",
        "species": {"SPECIES1": "1-8"},
        "species_to_types": [13],
        "temperature": 933.0,
        "sigma": 0.01,
        "out": str(tmp_path / "plumed.dat"),
    }))
    out = _run("plumed", "-c", str(cfg))
    assert out.returncode == 0, out.stderr
    assert (tmp_path / "plumed.dat").is_file()
    assert "METATOMIC" in (tmp_path / "plumed.dat").read_text()


@pytest.mark.parametrize("cmd, config, key", [
    ("entropy", {"start_frac": 0.3}, "run_dir"),
    ("entropy", {"run_dir": None}, "run_dir"),
    ("diagnose", {"start_frac": 0.3}, "run_dir"),
    ("diagnose", {"run_dir": None}, "run_dir"),
    ("encode", {"checkpoint": None}, "checkpoint"),
    ("plumed", {"out": "plumed.dat"}, None),
])
def test_a_missing_or_null_required_key_is_one_line(tmp_path, cmd, config, key):
    """The --help epilog's promise: a refusal is one line, without a traceback, also
    for a required key that is absent or null (the quickstart configs ship
    ``run_dir: null`` and ``checkpoint: null``, which their run scripts fill)."""
    cfg = tmp_path / f"{cmd}.yaml"
    cfg.write_text(yaml.safe_dump(config))
    out = _run(cmd, "-c", str(cfg), cwd=tmp_path)
    assert out.returncode != 0
    assert "Traceback" not in out.stderr, out.stderr
    assert out.stderr.strip().startswith(f"entrovamp {cmd}: "), out.stderr
    assert len(out.stderr.strip().splitlines()) == 1, out.stderr
    if key is not None:
        assert key in out.stderr


PLUMED_REQUIRED = ("out", "model", "species", "species_to_types", "temperature", "sigma")


def _plumed_config(tmp_path, key, state):
    """A valid plumed config with ``key`` removed (``absent``) or set to null."""
    cfg = {"model": "cv.pt", "species": {"SPECIES1": "1-8"}, "species_to_types": [13],
           "temperature": 933.0, "sigma": 0.01, "out": str(tmp_path / "plumed.dat")}
    if state == "absent":
        del cfg[key]
    else:
        cfg[key] = None
    path = tmp_path / "plumed.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return path


@pytest.mark.parametrize("state", ["absent", "null"])
@pytest.mark.parametrize("key", PLUMED_REQUIRED)
def test_plumed_refuses_each_required_key_absent_or_null_in_one_line(tmp_path, key, state):
    path = _plumed_config(tmp_path, key, state)
    out = _run("plumed", "-c", str(path), cwd=tmp_path)
    assert out.returncode == 1, (out.returncode, out.stderr)
    assert "Traceback" not in out.stderr, out.stderr
    lines = out.stderr.strip().splitlines()
    assert len(lines) == 1, out.stderr
    assert f"'{key}'" in lines[0], lines[0]
    assert not (tmp_path / "plumed.dat").exists()


@pytest.mark.parametrize("state", ["absent", "null"])
@pytest.mark.parametrize("key", PLUMED_REQUIRED[1:])
def test_plumed_required_key_refusal_keeps_its_traceback_on_request(tmp_path, monkeypatch,
                                                                     key, state):
    from entrovamp import cli
    monkeypatch.setenv(cli.TRACEBACK_ENV, "1")
    with pytest.raises(KeyError, match=key):
        cli.main(["plumed", "-c", str(_plumed_config(tmp_path, key, state))])


ES_AGI_CONFIGS = REPO / "experiments" / "es_agi" / "configs"


def _malformed_config(tmp_path, case):
    """(subcommand, config path) of a config whose nested entry lacks a key."""
    if case.startswith("plumed"):
        cfg = {"model": "cv.pt", "species": {"SPECIES1": "1-8"}, "species_to_types": [13],
               "temperature": 933.0, "sigma": 0.01, "out": str(tmp_path / "out.dat")}
        cfg.update({"plumed-walls-kappa": {"walls": {"at": 0.1}},
                    "plumed-walls-null": {"walls": {"at": None, "kappa": 100.0}},
                    "plumed-monitor-label": {"monitors": [{"model": "q.pt"}]},
                    "plumed-monitor-model": {"monitors": [{"label": "q"}]}}[case])
        cmd = "plumed"
    elif case == "encode-data-null":
        cfg, cmd = {"checkpoint": "x.ckpt", "data": None}, "encode"
    else:
        cfg = yaml.safe_load((ES_AGI_CONFIGS / "deck_path_hcp.yaml").read_text())
        cfg.update(export=str(ES_AGI_CONFIGS / "export.yaml"),
                   system=str(ES_AGI_CONFIGS.parent / "system.yaml"),
                   out=str(tmp_path / "out.dat"))
        if case == "deck-kappa-rule":
            cfg["kappa_rule"] = {"overshoot": 0.1}
        else:
            cfg["plumed"]["cvs"][1] = {"label": "s_hcp"}
        cmd = "deck"
    path = tmp_path / f"{case}.yaml"
    path.write_text(yaml.safe_dump(cfg))
    return cmd, path


MALFORMED = {
    "plumed-walls-kappa": "entrovamp plumed: plumed spec: a walls entry needs 'at' and "
                          "'kappa' (missing: ['kappa'])",
    "plumed-walls-null": "entrovamp plumed: plumed spec: a walls entry needs 'at' and "
                         "'kappa' (missing: ['at'])",
    "plumed-monitor-label": "entrovamp plumed: plumed spec: a monitors entry needs 'label' "
                            "and 'model' (missing: ['label'])",
    "plumed-monitor-model": "entrovamp plumed: plumed spec: a monitors entry needs 'label' "
                            "and 'model' (missing: ['model'])",
    "encode-data-null": "entrovamp encode: encode config must specify exactly one of "
                        "data.xyz_files (files to parse) and data.traj_npz (parsed "
                        "trajectory arrays)",
    "deck-kappa-rule": "deck: deck config: kappa_rule needs 'overshoot' and 'round_to' "
                       "(missing: ['round_to'])",
    "deck-cv-model": "deck: deck config: a plumed.cvs entry needs 'label' and 'model' "
                     "(missing: ['model'])",
}


@pytest.mark.parametrize("case", list(MALFORMED))
def test_a_nested_entry_without_its_key_is_one_line(tmp_path, case):
    cmd, path = _malformed_config(tmp_path, case)
    out = _run(cmd, "-c", str(path), cwd=tmp_path)
    assert out.returncode == 1, (out.returncode, out.stderr)
    assert "Traceback" not in out.stderr, out.stderr
    assert out.stderr.strip() == MALFORMED[case]
    assert not (tmp_path / "out.dat").exists()


@pytest.mark.parametrize("case", list(MALFORMED))
def test_a_nested_entry_refusal_keeps_its_traceback_on_request(tmp_path, monkeypatch, case):
    from entrovamp import cli
    from entrovamp._refusal import ConfigKeyError
    cmd, path = _malformed_config(tmp_path, case)
    monkeypatch.setenv(cli.TRACEBACK_ENV, "1")
    with pytest.raises(ConfigKeyError):
        cli.main([cmd, "-c", str(path)])


def _path_deck_config():
    cfg = yaml.safe_load((ES_AGI_CONFIGS / "deck_path_hcp.yaml").read_text())
    cfg.update(export=str(ES_AGI_CONFIGS / "export.yaml"), out="out.dat",
               system=str(ES_AGI_CONFIGS.parent / "system.yaml"))
    return cfg


_FLOORED = {"kind": "floored_kl", "symbol": "Ag", "references": ["alpha"],
            "eps": {"alpha": 0.1}, "out_dir": "o"}
_PATH_DECK_LINE = ("deck kind path must specify {!r} (the path numbers are computed from "
                   "the anchors, not copied)")

#: (subcommand, a config that passes every earlier check, its required keys, the line).
REQUIRED_TOP_KEYS = [
    ("export-cv", {"checkpoint": "c.ckpt", "symbol": "Ag", "n_states": 3, "out": "cv.pt"},
     ("checkpoint", "symbol", "n_states", "out"), "export-cv config must specify {!r}"),
    ("export-cv", {**_FLOORED, "checkpoint": "c.ckpt", "npz_path": "x.npz"},
     ("checkpoint", "symbol", "npz_path", "references", "eps", "out_dir"),
     "export-cv kind floored_kl must specify {!r}"),
    ("export-cv", {**_FLOORED, "features": {"subset": "s", "head_run": "r", "head": "h.pt"}},
     ("symbol", "references", "eps", "out_dir"), "export-cv kind floored_kl must specify {!r}"),
    ("deck", {"out": "out.dat", "plumed": {"model": "cv.pt", "species": {"SPECIES1": "1-8"},
                                          "species_to_types": [13], "temperature": 300,
                                          "sigma": 0.01}},
     ("plumed", "out"), "deck config must specify {!r}"),
    ("deck", _path_deck_config(), ("export", "anchors", "ends", "kappa_rule"), _PATH_DECK_LINE),
    ("svib", {"traj_file": "t.dump", "dt_fs": 1.0, "T_K": 300, "low_e_cut_eV": 0.001},
     ("traj_file", "dt_fs", "T_K", "low_e_cut_eV"), "svib config must specify {!r}"),
]
REQUIRED_TOP_CASES = [(cmd, cfg, key, line.format(key))
                      for cmd, cfg, keys, line in REQUIRED_TOP_KEYS for key in keys]


@pytest.mark.parametrize("state", ["absent", "null"])
@pytest.mark.parametrize("cmd,cfg,key,line", REQUIRED_TOP_CASES,
                         ids=[f"{c[0]}-{i}-{c[2]}" for i, c in enumerate(REQUIRED_TOP_CASES)])
def test_a_required_key_absent_or_null_is_one_line_everywhere(tmp_path, monkeypatch, cmd, cfg,
                                                              key, line, state):
    import copy

    from entrovamp import cli
    cfg = copy.deepcopy(cfg)
    if state == "absent":
        del cfg[key]
    else:
        cfg[key] = None
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg))
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(cli.TRACEBACK_ENV, raising=False)
    with pytest.raises(SystemExit) as exc:
        cli.main([cmd, "-c", str(path)])
    assert str(exc.value) == line
    assert not (tmp_path / "out.dat").exists()


@pytest.mark.parametrize("ends,line", [
    (["alpha", "nosuch"], "deck: path recalibration: no anchor for basin 'nosuch' (have "
                          "['alpha', 'cubic', 'hcp'])"),
])
def test_a_path_deck_end_without_an_anchor_is_one_line(tmp_path, monkeypatch, ends, line):
    from entrovamp import cli
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(cli.TRACEBACK_ENV, raising=False)
    cfg = dict(_path_deck_config(), ends=ends)
    with pytest.raises(SystemExit) as exc:
        cli._deck(cfg, ES_AGI_CONFIGS / "deck_path_hcp.yaml")
    assert str(exc.value) == line
    monkeypatch.setenv(cli.TRACEBACK_ENV, "1")
    with pytest.raises(KeyError, match="nosuch"):
        cli._deck(cfg, ES_AGI_CONFIGS / "deck_path_hcp.yaml")


@pytest.mark.parametrize("kind,callee", [("metad", "entrovamp.cv.write_plumed"),
                                         ("path", "entrovamp.cv.path.recalibrate")])
def test_a_keyerror_under_deck_that_is_not_a_config_refusal_keeps_its_traceback(
        tmp_path, monkeypatch, kind, callee):
    from entrovamp import cli

    def boom(*a, **k):
        raise KeyError("cache_key")
    monkeypatch.setattr(callee, boom)
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv(cli.TRACEBACK_ENV, raising=False)
    cfg = _path_deck_config() if kind == "path" else REQUIRED_TOP_KEYS[3][1]
    with pytest.raises(KeyError, match="cache_key"):
        cli._deck(dict(cfg), ES_AGI_CONFIGS / "deck_path_hcp.yaml")


@pytest.mark.parametrize("state", ["absent", "null"])
@pytest.mark.parametrize("key", ["subset", "head_run", "head"])
def test_a_features_key_absent_or_null_is_one_line(tmp_path, key, state):
    from entrovamp import cli
    feat = {"subset": "s", "head_run": "r", "head": "h.pt"}
    if state == "absent":
        del feat[key]
    else:
        feat[key] = None
    with pytest.raises(SystemExit) as exc:
        cli._export_cv({**_FLOORED, "features": feat})
    assert str(exc.value) == f"export-cv: features must specify {key!r}"


@pytest.mark.parametrize("state", ["absent", "null"])
def test_a_training_lag_absent_or_null_is_one_line(tmp_path, monkeypatch, state):
    from entrovamp import cli
    monkeypatch.delenv(cli.TRACEBACK_ENV, raising=False)
    data = {"npz_path": "x.npz", **({} if state == "absent" else {"lag": None})}
    with pytest.raises(SystemExit) as exc:
        cli._train({"data": data}, tmp_path / "train.yaml")
    assert str(exc.value) == "entrovamp train: config 'data' section must specify 'lag'"


def test_train_reads_a_relative_system_against_the_config(tmp_path, monkeypatch):
    """`system: ../system.yaml` in configs/x.yaml is the experiment's own spec, from
    any working directory -- it is what gives a joint run its phase partition."""
    from entrovamp import cli

    exp = tmp_path / "exp"
    (exp / "configs").mkdir(parents=True)
    (exp / "system.yaml").write_text(yaml.safe_dump({
        "name": "T", "data_root": "d",
        "phases": {"liquid": {"files": ["l.dump"]}, "solid": {"files": ["s.dump"]}},
        "blocks": [{"phase": "liquid", "npz_block": 0}, {"phase": "solid", "npz_block": 1}],
        "phase_partition": {"liquid": [0, 1, 2], "solid": [3]}}))
    cfg_path = exp / "configs" / "joint.yaml"
    seen = {}
    monkeypatch.setattr("entrovamp.train.run_training",
                        lambda cfg, **kw: seen.update(kw) or "best.ckpt")
    monkeypatch.chdir(tmp_path)                      # NOT the config's directory
    cli._train({"system": "../system.yaml"}, cfg_path)
    assert seen["spec"].partition_list() == [[0, 1, 2], [3]]


def test_deck_writes_the_metad_line_from_the_yaml(tmp_path):
    """`deck` keeps the write_plumed spec under `plumed:`; an explicit height is the
    height, not the k_B T rule, and null flush/fmt write neither."""
    cfg = tmp_path / "deck.yaml"
    out = tmp_path / "deck" / "plumed.dat"
    cfg.write_text(yaml.safe_dump({
        "out": str(out),
        "plumed": {"label": "h", "model": "cv.pt", "species": {"SPECIES1": "1-500"},
                   "species_to_types": [13], "temperature": 750, "sigma": 0.002,
                   "height": 0.1, "pace": 25, "biasfactor": 100, "stride": 100,
                   "flush_stride": None, "fmt": None},
    }))
    res = _run("deck", "-c", str(cfg))
    assert res.returncode == 0, res.stderr
    text = out.read_text()
    assert ("metad: METAD ARG=h PACE=25 HEIGHT=0.1000 SIGMA=0.0020000 BIASFACTOR=100 "
            "TEMP=750 FILE=HILLS") in text
    assert "FLUSH" not in text and "FMT=" not in text
    assert "PRINT ARG=h,metad.bias FILE=COLVAR STRIDE=100\n" in text


def test_deck_needs_its_plumed_block(tmp_path):
    cfg = tmp_path / "deck.yaml"
    cfg.write_text(yaml.safe_dump({"out": str(tmp_path / "p.dat"), "sigma": 0.002}))
    res = _run("deck", "-c", str(cfg))
    assert res.returncode != 0 and "plumed" in (res.stderr + res.stdout)


def test_set_overrides_a_dotted_key_with_a_typed_value():
    from entrovamp.cli import apply_overrides
    cfg = {"training": {"num_epochs": 35}, "data": {"lag": 1}}
    apply_overrides(cfg, ["training.num_epochs=2", "training.limit_train_batches=20",
                          "checkpoint_dir=_smoke", "loss.ce_eps=1.0e-8", "x.y=null"])
    assert cfg["training"] == {"num_epochs": 2, "limit_train_batches": 20}
    assert cfg["checkpoint_dir"] == "_smoke" and cfg["loss"]["ce_eps"] == 1e-8
    assert cfg["x"]["y"] is None
    with pytest.raises(SystemExit):
        apply_overrides(cfg, ["data.lag.inner=3"])        # lag is not a mapping
    with pytest.raises(SystemExit):
        apply_overrides(cfg, ["no_equals_sign"])


def test_set_warns_once_for_a_key_the_config_does_not_hold_and_applies_it(capsys):
    """A key not in the loaded config is applied (a valid optional key may be absent
    from a YAML) with one stderr line; a key the config holds, even as null, is silent."""
    from entrovamp.cli import apply_overrides
    cfg = {"training": {"max_epochs": 3}, "checkpoint": None}
    apply_overrides(cfg, ["training.num_epoch=1"])
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1, err
    assert "--set training.num_epoch" in err[0] and "not in the config" in err[0]
    assert "spelling" in err[0]
    assert cfg["training"] == {"max_epochs": 3, "num_epoch": 1}       # applied
    apply_overrides(cfg, ["training.max_epochs=2", "checkpoint=x.ckpt"])
    assert capsys.readouterr().err == ""
    assert cfg["training"]["max_epochs"] == 2 and cfg["checkpoint"] == "x.ckpt"
    # a new branch is one line too, not one per level
    apply_overrides(cfg, ["loss.ce_eps=1.0e-8"])
    assert len(capsys.readouterr().err.strip().splitlines()) == 1


@pytest.mark.parametrize("cfg,item", [({"a": None}, "a.b=1"),       # a null parent
                                      ({"files": ["x"]}, "files.0=y"),  # a list index
                                      ({"lag": 3}, "lag.inner=1")])     # a scalar parent
def test_a_refused_set_key_gives_the_refusal_alone(capsys, cfg, item):
    """The warning used to be printed before the assignment, so a refused key showed
    "not in the config; applied anyway" and then the refusal: two lines that
    contradict each other. Now the refusal is the only line."""
    from entrovamp.cli import apply_overrides
    with pytest.raises(SystemExit, match="not a mapping"):
        apply_overrides(cfg, [item])
    assert capsys.readouterr().err == ""


QS = REPO / "experiments" / "quickstart" / "configs"

#: The keys a user of the quickstart most naturally changes; each is read with a default
#: by the subcommand of its config, so each is silent there.
QUICKSTART_PROBE = {
    ("entropy", "entropy.yaml"): ("m", "stride", "skip_frames", "start_frac", "sieve_frac",
                                  "sieve_frames", "probs_file", "m_scan", "traj_start"),
    ("diagnose", "diagnose.yaml"): ("m", "stride", "own_motion_cut", "rare_occupancy",
                                    "dt_ps", "log", "lag_scan.thresh", "lag_scan.n",
                                    "lag_scan.lag_max", "lag_scan.lag_min",
                                    "lag_scan.tmax_ps", "lag_scan.dense_upto_frames"),
    ("train", "train.yaml"): ("training.log_every_n_steps", "training.gradient_clip_val",
                              "data.max_frames", "training.weight_decay",
                              "training.lr_warmup_epochs", "training.anneal_epochs",
                              "training.eta_min", "training.learning_rate", "loss.ce_eps",
                              "loss.lambda_ce", "loss.loss_weights", "loss.ce_endpoints",
                              "loss.phase_partition", "loss.phase_by_block",
                              "loss.ce_element", "loss.vamp2_eps"),
}


@pytest.mark.parametrize("cmd,config", list(QUICKSTART_PROBE))
def test_an_optional_key_its_subcommand_reads_is_set_silently(capsys, cmd, config):
    from entrovamp.cli import apply_overrides, load_config
    for key in QUICKSTART_PROBE[cmd, config]:
        cfg = load_config(str(QS / config))
        apply_overrides(cfg, [f"{key}=8"], cmd)
        assert capsys.readouterr().err == "", (cmd, key)


def test_a_key_is_silent_only_on_the_subcommand_that_reads_it(capsys):
    """The sets are per subcommand: `traj_file` is read by entropy, not by train, so
    `train --set traj_file=...` changes nothing and says so. A typo warns everywhere."""
    from entrovamp.cli import apply_overrides
    apply_overrides({}, ["traj_file=x.npz", "conf_thresh=0.1"], "diagnose")
    assert capsys.readouterr().err == ""
    apply_overrides({}, ["traj_file=x.npz"], "train")
    assert "--set traj_file:" in capsys.readouterr().err
    apply_overrides({}, ["conf_thresh=0.1"], "entropy")
    assert "--set conf_thresh:" in capsys.readouterr().err
    for cmd in ("train", "entropy", "diagnose", None):
        apply_overrides({"training": {"max_epochs": 3}}, ["training.num_epoch=2"], cmd)
        assert "--set training.num_epoch:" in capsys.readouterr().err, cmd
    # num_epochs / max_epochs are read, but one shadows the other: still the line
    apply_overrides({"training": {"max_epochs": 3}}, ["training.num_epochs=2"], "train")
    assert "--set training.num_epochs:" in capsys.readouterr().err


def _source(entry: str) -> str:
    """The text of one READ_BY source: a module, or the named functions (methods too) of
    one."""
    import ast
    path, _, funcs = entry.partition(":")
    text = (REPO / "src" / "entrovamp" / path).read_text()
    if not funcs:
        return text
    tree = ast.parse(text)
    found = [n for n in ast.walk(tree)
             if isinstance(n, ast.FunctionDef) and n.name in funcs.split(",")]
    assert {n.name for n in found} == set(funcs.split(",")), (entry, "a function is gone")
    return "\n".join(ast.get_source_segment(text, n) for n in found)


def _get_keys(entry: str, names: dict[str, str]) -> set[str]:
    """Every `<name>.get("x"` in a source, for the names READ_BY gives it, as the
    dotted key `<prefix>x`."""
    import ast
    keys = set()
    for n in ast.walk(ast.parse(_source(entry))):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and n.func.attr == "get" and isinstance(n.func.value, ast.Name)
                and n.func.value.id in names and n.args
                and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str)):
            keys.add(names[n.func.value.id] + n.args[0].value)
    return keys


def _read(cmd: str) -> set[str]:
    from entrovamp import cli
    return set().union(*(_get_keys(src, names) for src, names in cli.READ_BY[cmd]))


def _constants(node) -> list[str] | None:
    """The strings of a literal tuple / list / set of string constants, else None."""
    import ast
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)) and all(
            isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts):
        return [e.value for e in node.elts]
    return None


#: Reads whose key cannot be named from the source alone, each with why it may stay so.
UNRESOLVED_OK = {
    # `[k for k in _REMOVED_KEYS if k in config]`: the removed keys, refused when present
    ("diagnose", "diagnose.py", "k"),
}


def _indirect_keys(entry: str, names: dict[str, str]) -> tuple[set[str], set[str]]:
    """The keys a source reads otherwise than by ``<name>.get("x")``: by
    ``<name>.setdefault("x", ...)``, ``"x" in <name>``, and ``<name>.get(v)`` /
    ``v in <name>`` where ``v`` is a loop (or comprehension) variable over string
    constants, or a parameter its callers in the same source pass a constant. Returns
    (keys, the variable names it could not resolve)."""
    import ast
    tree = ast.parse(_source(entry))
    parent = {}
    for node in ast.walk(tree):
        for child in ast.iter_child_nodes(node):
            parent[child] = node

    def resolve(var: ast.Name) -> list[str] | None:
        node = var
        while node in parent:
            node = parent[node]
            gens = ([node] if isinstance(node, ast.For) else
                    node.generators if isinstance(node, (ast.ListComp, ast.SetComp,
                                                         ast.GeneratorExp, ast.DictComp))
                    else [])
            for g in gens:
                if isinstance(g.target, ast.Name) and g.target.id == var.id:
                    return _constants(g.iter)
            if isinstance(node, ast.FunctionDef) and var.id in [a.arg for a in
                                                                  node.args.args]:
                pos = [a.arg for a in node.args.args].index(var.id)
                passed = [c.args[pos].value for c in ast.walk(tree)
                          if isinstance(c, ast.Call) and isinstance(c.func, ast.Name)
                          and c.func.id == node.name and len(c.args) > pos
                          and isinstance(c.args[pos], ast.Constant)]
                return passed or None
        return None

    keys, unresolved = set(), set()

    def add(prefix: str, arg) -> None:
        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
            keys.add(prefix + arg.value)
        elif isinstance(arg, ast.Name):
            got = resolve(arg)
            if got is None:
                unresolved.add(arg.id)
            else:
                keys.update(prefix + k for k in got)
        else:
            unresolved.add(ast.unparse(arg))

    for n in ast.walk(tree):
        if (isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                and isinstance(n.func.value, ast.Name) and n.func.value.id in names
                and n.args):
            prefix = names[n.func.value.id]
            if n.func.attr == "setdefault":
                add(prefix, n.args[0])
            elif n.func.attr == "get" and not isinstance(n.args[0], ast.Constant):
                add(prefix, n.args[0])
        if isinstance(n, ast.Compare) and len(n.ops) == 1 and isinstance(
                n.ops[0], (ast.In, ast.NotIn)):
            right = n.comparators[0]
            if isinstance(right, ast.Name) and right.id in names:
                add(names[right.id], n.left)
    return keys, unresolved


def _read_indirectly(cmd: str) -> set[str]:
    from entrovamp import cli
    keys = set()
    for src, names in cli.READ_BY[cmd]:
        got, unresolved = _indirect_keys(src, names)
        for var in unresolved:
            assert (cmd, src.partition(":")[0], var) in UNRESOLVED_OK, (
                f"{cmd}: {src} reads the config through {var!r}, which this test cannot "
                f"name: resolve it, or list it in UNRESOLVED_OK with why")
        keys |= got
    return keys


def test_every_optional_key_a_driver_reads_is_in_its_subcommands_set():
    """DRIFT: a `.get("x"` added to a source READ_BY lists, and not to READ_WHEN_ABSENT
    (or the commented _WARN_ANYWAY), fails here, before a user meets a false warning."""
    from entrovamp import cli
    assert set(cli.READ_BY) == set(cli.SUBCOMMANDS) == set(cli.READ_WHEN_ABSENT)
    for cmd in cli.READ_BY:
        missing = _read(cmd) - cli.READ_WHEN_ABSENT[cmd] - cli._WARN_ANYWAY
        assert not missing, (cmd, sorted(missing))


def test_every_key_a_driver_reads_otherwise_is_in_its_subcommands_set():
    """DRIFT, the other forms: `<name>.get(key)` with `key` a loop over constants or a
    parameter given a constant, `<name>.setdefault("x")`, `"x" in <name>`. A key read
    that way and missing from READ_WHEN_ABSENT would warn "a key the subcommand does not
    read changes nothing" on a key it does read (svib's `kind` did)."""
    from entrovamp import cli
    for cmd in cli.READ_BY:
        missing = _read_indirectly(cmd) - cli.READ_WHEN_ABSENT[cmd] - cli._WARN_ANYWAY
        assert not missing, (cmd, sorted(missing))


def test_the_indirect_reads_are_found():
    """The walk above is not vacuous: it finds the reads that once warned falsely."""
    found = {cmd: _read_indirectly(cmd) for cmd in ("svib", "train", "export-cv",
                                                     "encode")}
    assert {"kind", "quadrature", "dt_fs", "T_K", "low_e_cut_eV"} <= found["svib"]
    assert {"data.data_root", "data.features_dir", "model.features.dim"} <= found["train"]
    assert {"val_frac", "test_frac"} <= found["export-cv"]
    assert {"checkpoint", "out_dir"} <= found["encode"]


def test_a_key_under_a_free_mapping_is_silent(capsys):
    """`mass_amu.Ag`: the mapping's keys are data (an element), so a key under a
    mapping the subcommand reads is silent; under one it does not read, it warns."""
    from entrovamp.cli import apply_overrides
    apply_overrides({}, ["mass_amu.Ag=107.87", "type_map.1=Ag"], "svib")
    apply_overrides({}, ["data.type_map.1=47"], "train")
    assert capsys.readouterr().err == ""
    apply_overrides({}, ["mass_amu.Ag=107.87"], "train")
    assert "--set mass_amu.Ag:" in capsys.readouterr().err
    apply_overrides({}, ["training.patience=3"], "train")     # not read: still warns
    assert "--set training.patience:" in capsys.readouterr().err


def test_every_key_of_a_set_is_read_where_its_subcommand_reads():
    """The reverse: each key of READ_WHEN_ABSENT[cmd] is read by a source READ_BY names
    for cmd, through the name READ_BY gives its block (found above); the few keys read
    otherwise (named in READ_WHEN_ABSENT's comment) as `["<leaf>"]`, `"<leaf>" in` or
    `.get("<leaf>"` there."""
    from entrovamp import cli
    for cmd, keys in cli.READ_WHEN_ABSENT.items():
        others = keys - _read(cmd) - _read_indirectly(cmd)
        assert others == READ_OTHERWISE.get(cmd, set()), (cmd, sorted(others))
        text = "\n".join(_source(src) for src, _ in cli.READ_BY[cmd])
        for key in others:
            leaf = key.rsplit(".", 1)[-1]
            assert f'["{leaf}"]' in text, (cmd, key)


#: The keys of READ_WHEN_ABSENT that neither walk above finds, by subcommand: added by
#: hand, each must be read by subscript (`cfg["x"]`) in a source READ_BY names. None
#: today: every listed key is found by a walk.
READ_OTHERWISE: dict[str, set[str]] = {}


def test_a_path_deck_reads_anchors_manifest_and_warns_on_a_misspelling(capsys):
    """A path deck config with `anchors: {source: recorded}` has no manifest; `--set
    anchors.manifest=` is read by _path_deck, so it is silent, and a misspelt key under
    `anchors.` still warns."""
    from entrovamp.cli import apply_overrides, load_config
    path = REPO / "experiments" / "es_agi" / "configs" / "deck_path_hcp.yaml"
    cfg = load_config(str(path))
    assert cfg["kind"] == "path" and "manifest" not in cfg["anchors"]
    apply_overrides(cfg, ["anchors.source=measured", "anchors.manifest=m.json"], "deck")
    assert capsys.readouterr().err == ""
    assert cfg["anchors"] == {"source": "measured", "manifest": "m.json"}
    apply_overrides(load_config(str(path)), ["anchors.manifst=m.json"], "deck")
    err = capsys.readouterr().err.strip().splitlines()
    assert len(err) == 1 and "--set anchors.manifst:" in err[0], err


def test_main_passes_the_subcommand_to_the_set_check(monkeypatch, capsys):
    """`m` is read by entropy and not by train: through main, the same --set is silent
    on the one and warned on the other (main must pass its subcommand)."""
    from entrovamp import cli
    for cmd in ("entropy", "train"):
        monkeypatch.setitem(cli._HANDLERS, cmd, lambda cfg, path=None: "")
    assert cli.main(["entropy", "-c", str(QS / "entropy.yaml"), "--set", "m=8"]) == 0
    assert capsys.readouterr().err == ""
    assert cli.main(["train", "-c", str(QS / "train.yaml"), "--set", "m=8"]) == 0
    assert "--set m: not in the config" in capsys.readouterr().err


def _logical_lines(script: Path) -> list[str]:
    """The script's command lines, continuations joined, comments dropped."""
    text = script.read_text().replace("\\\n", " ")
    return [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


def _committed_set_commands():
    """(script, subcommand, configs, key) for every `--set key=` of a committed
    experiments/*/run/**/*.sh, bound to the `entrovamp.cli <subcommand>` it is passed
    to: on that line, or through an array (`traj=(--set ...)`) a cli line expands. The
    configs are the command's `-c` argument, relative to the experiment or the repo, a
    `${ph}` in it matched against every file of configs/ (each must be quiet); a `-c`
    that names no committed file is an error here rather than a looser check."""
    import re
    found = []
    for script in sorted((REPO / "experiments").glob("*/run/**/*.sh")):
        exp = REPO / "experiments" / script.relative_to(REPO / "experiments").parts[0]
        lines = _logical_lines(script)
        for i, ln in enumerate(lines):
            keys = re.findall(r"--set\s+[\"']?([A-Za-z_][\w.]*)=", ln)
            if not keys:
                continue
            arr = re.match(r"\s*([A-Za-z_]\w*)=\(", ln)
            if ln.split()[0] in ("echo", "printf"):
                continue        # a message that names the flag: no override
            # anything else (a console script, a wrapper function, a string variable)
            # must be read here, not passed silently
            assert "entrovamp.cli" in ln or arr, (script, ln)
            users = [ln]
            if arr and "entrovamp.cli" not in ln:
                users = [u for u in lines if "${" + arr.group(1) + "[@]" in u
                         and "entrovamp.cli" in u]
            assert users, (script, ln)
            for use in users:
                sub = re.search(r"entrovamp\.cli\s+([a-z-]+)", use).group(1)
                arg = re.search(r"(?:-c|--config)\s+\"?([^\"\s]+)\"?", use).group(1)
                pattern = arg.replace("${ph}", "*")
                configs = sorted({p for base in (exp, REPO) for p in base.glob(pattern)})
                assert configs, (script, arg)
                found += [(script.name, sub, configs, k) for k in keys]
    return found + _own_data_set_commands()


#: scripts/own_data.sh passes its config as a variable; the configs each subcommand is
#: given there, by the run/ steps of the two entropy experiments
OWN_DATA_CONFIGS = {"encode": "encode.yaml", "entropy": "entropy_*.yaml",
                    "diagnose": "entropy_*.yaml", "svib": "svib_*.yaml"}


def _own_data_set_commands():
    """(script, subcommand, configs, key) for every `--set key=` scripts/own_data.sh adds to
    an `entrovamp.cli` command, and the svib keys its helper prints as `key=value`."""
    import re
    script = REPO / "scripts" / "own_data.sh"
    lines = _logical_lines(script)
    configs = {sub: sorted(p for exp in ("entropy_agi", "entropy_lps")
                           for p in (REPO / "experiments" / exp / "configs").glob(pattern))
               for sub, pattern in OWN_DATA_CONFIGS.items()}
    found = []
    for ln in lines:
        m = re.search(r"entrovamp\.cli\s+([a-z-]+)", ln)
        keys = re.findall(r"--set\s+[\"']?([A-Za-z_][\w.]*)=", ln)
        if m and keys:
            assert m.group(1) in configs, ln
            found += [(script.name, m.group(1), configs[m.group(1)], k) for k in keys]
    svib = re.findall(r'^print\(f?"([A-Za-z_]\w*)=', script.read_text(), flags=re.M)
    assert set(svib) == {"md_run", "traj_file", "dt_fs", "T_K"}, svib
    found += [(script.name, "svib", configs["svib"], k) for k in svib]
    assert all(configs.values())
    return found


def test_no_committed_run_command_prints_the_set_warning(capsys):
    """Every `--set key=` of a committed run/*.sh is silent on the config its command
    passes and the subcommand it runs. A command that warns on a key the code reads
    teaches users to ignore the warning."""
    from entrovamp.cli import apply_overrides, load_config
    found = _committed_set_commands()
    assert {k for _, _, _, k in found} >= {"training.limit_train_batches", "run_dir",
                                            "checkpoint", "traj_file", "diagnose_out"}, found
    for script, sub, configs, key in found:
        for path in configs:
            apply_overrides(load_config(str(path)), [f"{key}=1"], sub)
            assert capsys.readouterr().err == "", (script, sub, path.name, key)


def test_svibs_own_refusals_honour_entrovamp_traceback(tmp_path, monkeypatch):
    """svib.py turns two library exceptions into SystemExit itself (an md_run that does
    not resolve, a frame window out of range); ENTROVAMP_TRACEBACK=1 re-raises them."""
    from entrovamp import cli
    cfg = tmp_path / "svib.yaml"
    cfg.write_text(yaml.safe_dump({"md_run": "no_such_system/no_such_run", "T_K": 300}))
    monkeypatch.delenv(cli.TRACEBACK_ENV, raising=False)
    with pytest.raises(SystemExit):
        cli.main(["svib", "-c", str(cfg)])
    monkeypatch.setenv(cli.TRACEBACK_ENV, "1")
    with pytest.raises((ValueError, FileNotFoundError)) as exc:
        cli.main(["svib", "-c", str(cfg)])
    assert not isinstance(exc.value, SystemExit)


def test_the_help_set_example_takes_effect_on_the_quickstart_config(capsys):
    import re
    from entrovamp.cli import _EPILOG, apply_overrides, load_config
    (example,) = re.findall(r"--set ([a-z_.]+=\d+)", _EPILOG)
    cfg = load_config(str(REPO / "experiments" / "quickstart" / "configs" / "train.yaml"))
    key, value = example.split("=")
    before = cfg["training"][key.split(".")[1]]
    apply_overrides(cfg, [example])
    assert capsys.readouterr().err == "", "the example warns: it is not in the config"
    assert cfg["training"][key.split(".")[1]] == int(value) != before


def test_export_cv_refuses_a_partition_that_does_not_cover_n_states(tmp_path):
    """The spec is READ: the CV sums over n_states states, and a joint system's
    partition names which ones are which phase -- the two must be one set. Refused
    before any checkpoint is opened."""
    from entrovamp import cli
    exp = tmp_path / "exp"
    (exp / "configs").mkdir(parents=True)
    (exp / "system.yaml").write_text(yaml.safe_dump({
        "name": "T", "data_root": "d",
        "phases": {"liquid": {"files": ["l.dump"]}, "solid": {"files": ["s.dump"]}},
        "blocks": [{"phase": "liquid", "npz_block": 0}, {"phase": "solid", "npz_block": 1}],
        "phase_partition": {"liquid": [0, 1, 2], "solid": [3]}}))
    cfg = {"system": "../system.yaml", "checkpoint": "nowhere.ckpt", "symbol": "Al",
           "n_states": 3, "out": str(tmp_path / "cv.pt")}
    with pytest.raises(SystemExit, match="phase_partition"):
        cli._export_cv(cfg, exp / "configs" / "export.yaml")
    cfg["n_states"] = 4
    with pytest.raises(SystemExit, match="checkpoint not found"):
        cli._export_cv(cfg, exp / "configs" / "export.yaml")


def test_the_softmax_entropy_manifest_records_torch_and_metatomic(tmp_path):
    """The export manifest records the torch AND metatomic versions,
    for the softmax-entropy CV as the floored-KL one already did."""
    import json
    from importlib.metadata import version

    import torch
    from entrovamp import cli
    from entrovamp.models import PerSiteVAMPNet
    hp = {"atomic_numbers": [13] * 8, "num_states_per_element": {"Al": 3},
          "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 8,
                  "max_radius": 5.0}}
    torch.manual_seed(0)
    model = PerSiteVAMPNet(hp)
    ckpt = tmp_path / "tiny.ckpt"
    torch.save({"hyper_parameters": hp,
                "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               ckpt)
    manifest = tmp_path / "m" / "export_manifest.json"
    cli._export_cv({"checkpoint": str(ckpt), "symbol": "Al", "n_states": 3,
                    "out": str(tmp_path / "cv.pt"), "manifest": str(manifest)})
    m = json.loads(manifest.read_text())
    assert m["torch"] == torch.__version__
    assert m["metatomic_torch"] == version("metatomic-torch")    # setup_env.sh installs it
    assert m["kind"] == "softmax_entropy" and len(m["checkpoint_sha256"]) == 64


@pytest.mark.parametrize("smooth", [False, True])
def test_export_cv_says_when_the_cutoff_is_hard_and_records_it(tmp_path, capsys, smooth):
    """The paper's hard cutoff is the default of every model a user copies: the export
    prints one stderr line when it exports one, none for a smooth cutoff, and the
    manifest records smooth_cutoff and max_radius."""
    import json

    import torch
    from entrovamp import cli
    from entrovamp.models import PerSiteVAMPNet
    hp = {"atomic_numbers": [13] * 8, "num_states_per_element": {"Al": 3},
          "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 8,
                  "max_radius": 4.5, **({"smooth_cutoff": True} if smooth else {})}}
    torch.manual_seed(0)
    model = PerSiteVAMPNet(hp)
    ckpt = tmp_path / "tiny.ckpt"
    torch.save({"hyper_parameters": hp,
                "state_dict": {f"model.{k}": v for k, v in model.state_dict().items()}},
               ckpt)
    manifest = tmp_path / "m.json"
    cli._export_cv({"checkpoint": str(ckpt), "symbol": "Al", "n_states": 3,
                    "out": str(tmp_path / "cv.pt"), "manifest": str(manifest)})
    err = capsys.readouterr().err
    assert ("HARD radial cutoff" in err) is (not smooth)
    if not smooth:
        assert "max_radius 4.5" in err and "smooth_cutoff: true" in err
    m = json.loads(manifest.read_text())
    assert m["smooth_cutoff"] is smooth and m["max_radius"] == 4.5


def _unprepared_tiny_run(tmp_path):
    """A run directory with no diagnose/ or entropy/ folder, and a config with no
    output path: nothing will be written, and the command must say so."""
    import shutil
    tiny = REPO / "data" / "tiny" / "agi_hcp_400K"
    run = tmp_path / "run"
    run.mkdir()
    shutil.copy(tiny / "probs.npz", run / "probs.npz")
    shutil.copy(tiny / "traj.npz", run / "traj.npz")
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"run_dir: {run}\nelement: Ag\nsieve_frames: 100\nm: 12\n")
    return run, cfg


@pytest.mark.parametrize("cmd,what,folder", [("diagnose", "diagnosis", "diagnose"),
                                             ("entropy", "entropy report", "entropy")])
def test_a_command_that_writes_nothing_says_so_on_stderr(tmp_path, capsys, cmd, what,
                                                         folder):
    from entrovamp import cli
    run, cfg = _unprepared_tiny_run(tmp_path)
    assert cli.main([cmd, "-c", str(cfg)]) == 0
    err = capsys.readouterr().err.strip().splitlines()
    line = [l for l in err if l.startswith(f"entrovamp {cmd}: no {what} written")]
    assert len(line) == 1, err
    out_key = "diagnose_out" if cmd == "diagnose" else "out"
    assert out_key in line[0] and str(run / folder) in line[0]
    assert sorted(p.name for p in run.iterdir()) == ["probs.npz", "traj.npz"]


@pytest.mark.parametrize("cmd", ["diagnose", "entropy"])
def test_a_command_that_writes_says_nothing_on_stderr(tmp_path, capsys, cmd):
    from entrovamp import cli, runs
    run, cfg = _unprepared_tiny_run(tmp_path)
    runs.prepare(run)
    assert cli.main([cmd, "-c", str(cfg)]) == 0
    assert "written" not in capsys.readouterr().err


# --- refusals are one line, not a traceback (as in svib) ---------------------------

@pytest.mark.parametrize("override,needle", [("gap_warn=100", "gap_warn is no longer"),
                                             ("gap_max=0.5", "gap_max must be")])
def test_diagnose_turns_a_config_refusal_into_one_line(tmp_path, override, needle):
    from entrovamp import cli
    run, cfg = _unprepared_tiny_run(tmp_path)
    with pytest.raises(SystemExit) as exc:
        cli.main(["diagnose", "-c", str(cfg), "--set", override])
    assert str(exc.value).startswith("entrovamp diagnose: ")
    assert needle in str(exc.value)


def test_entropy_turns_a_missing_run_dir_into_one_line(tmp_path):
    from entrovamp import cli
    cfg = tmp_path / "c.yaml"
    cfg.write_text(f"run_dir: {tmp_path / 'no_such_run'}\nelement: Ag\n")
    with pytest.raises(SystemExit) as exc:
        cli.main(["entropy", "-c", str(cfg)])
    assert str(exc.value).startswith("entrovamp entropy: ")
    assert "no_such_run" in str(exc.value)


def test_encode_turns_a_missing_checkpoint_into_one_line(tmp_path):
    from entrovamp import cli
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"run_dir": str(tmp_path),
                                   "checkpoint": str(tmp_path / "no_such.ckpt"),
                                   "data": {"traj_npz": ["traj.npz"]}}))
    with pytest.raises(SystemExit) as exc:
        cli.main(["encode", "-c", str(cfg)])
    assert str(exc.value).startswith("entrovamp encode: ")


@pytest.mark.parametrize("cmd", ["entropy", "encode", "diagnose", "train"])
def test_entrovamp_traceback_gives_a_refusal_its_traceback_back(tmp_path, monkeypatch,
                                                                capsys, cmd):
    """A refusal is one line; ENTROVAMP_TRACEBACK=1 re-raises the exception itself
    (with file, line and stack), and 0 or unset keeps the one line."""
    from entrovamp import cli
    cfg = tmp_path / "c.yaml"
    if cmd == "encode":
        cfg.write_text(yaml.safe_dump({"run_dir": str(tmp_path),
                                       "checkpoint": str(tmp_path / "no_such.ckpt"),
                                       "data": {"traj_npz": ["traj.npz"]}}))
    elif cmd == "train":
        cfg.write_text(yaml.safe_dump({"system": str(tmp_path / "no_such_system.yaml")}))
    else:
        cfg.write_text(f"run_dir: {tmp_path / 'no_such_run'}\nelement: Ag\n")
    for off in (None, "0"):
        if off is None:
            monkeypatch.delenv(cli.TRACEBACK_ENV, raising=False)
        else:
            monkeypatch.setenv(cli.TRACEBACK_ENV, off)
        with pytest.raises(SystemExit) as exc:
            cli.main([cmd, "-c", str(cfg)])
        assert str(exc.value).startswith(f"entrovamp {cmd}: ")
    monkeypatch.setenv(cli.TRACEBACK_ENV, "1")
    with pytest.raises((ValueError, FileNotFoundError)) as exc:
        cli.main([cmd, "-c", str(cfg)])
    assert not isinstance(exc.value, SystemExit) and exc.traceback


def test_the_help_names_the_traceback_switch(capsys):
    from entrovamp import cli
    with pytest.raises(SystemExit):
        cli.main(["--help"])
    assert "ENTROVAMP_TRACEBACK=1" in " ".join(capsys.readouterr().out.split())


def test_a_programming_error_in_a_driver_keeps_its_traceback(tmp_path, monkeypatch):
    from entrovamp import cli, diagnose
    run, cfg = _unprepared_tiny_run(tmp_path)

    def boom(*a, **k):
        raise TypeError("a bug")
    monkeypatch.setattr(diagnose, "run_diagnose", boom)
    with pytest.raises(TypeError, match="a bug"):
        cli.main(["diagnose", "-c", str(cfg)])


@pytest.mark.parametrize("cmd,callee", [("encode", "entrovamp.encode.run_encode"),
                                        ("entropy", "entrovamp.entropy.pipeline.run_entropy"),
                                        ("diagnose", "entrovamp.diagnose.run_diagnose"),
                                        ("plumed", "entrovamp.cv.write_plumed")])
def test_a_keyerror_that_is_not_a_config_refusal_keeps_its_traceback(tmp_path, monkeypatch,
                                                                     cmd, callee):
    from entrovamp import cli

    def boom(*a, **k):
        raise KeyError("cache_key")
    monkeypatch.setattr(callee, boom)
    monkeypatch.delenv(cli.TRACEBACK_ENV, raising=False)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"run_dir": str(tmp_path), "out": str(tmp_path / "o")}))
    with pytest.raises(KeyError, match="cache_key"):
        cli.main([cmd, "-c", str(cfg)])


def test_encode_refuses_a_checkpoint_that_is_not_lightnings_in_one_line(tmp_path):
    import torch
    from entrovamp import cli
    ckpt = tmp_path / "plain.ckpt"
    torch.save({"weights": 1}, ckpt)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"checkpoint": str(ckpt),
                                   "data": {"traj_npz": ["traj.npz"]}}))
    with pytest.raises(SystemExit) as exc:
        cli.main(["encode", "-c", str(cfg)])
    assert str(exc.value).startswith("entrovamp encode: ")
    assert "expected a Lightning checkpoint" in str(exc.value)


def test_a_config_key_refusal_prints_its_message_unquoted():
    from entrovamp._refusal import ConfigKeyError
    exc = ConfigKeyError("entropy config must specify run_dir")
    assert isinstance(exc, KeyError)
    assert str(exc) == "entropy config must specify run_dir"


@pytest.mark.parametrize("flag", [["--conf-thresh", "0.2"], ["--checkpoint", "x.ckpt"]])
def test_figures_only_refuses_the_flags_it_would_ignore(tmp_path, capsys, flag):
    """--figures-only redraws from the JSON alone, so a flag that changes the diagnosis
    is refused by name instead of being silently dropped."""
    from entrovamp import cli
    with pytest.raises(SystemExit):
        cli.main(["diagnose", "--figures-only", str(tmp_path / "x.json"), *flag])
    err = capsys.readouterr().err
    for name in ("--conf-thresh", "--checkpoint"):
        assert name in err, (flag, err)


def test_entropy_takes_the_specs_only_phase_as_diagnose_does(tmp_path, capsys):
    """A config naming no phase, beside a spec with exactly one: `diagnose` already
    takes that phase; `entropy` must too, or the one config works under one command
    and is refused by the other."""
    import json

    from entrovamp import cli
    run, _ = _unprepared_tiny_run(tmp_path)
    spec = tmp_path / "system.yaml"
    spec.write_text(yaml.safe_dump({
        "name": "tiny", "data_root": ".", "timestep_fs": 10, "type_map": {1: 47, 2: 53},
        "sieve_frames": 100, "phases": {"hcp": {"files": ["x.dump"],
                                                "first_shell_cn": {"Ag": 12}}}}))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"run_dir": str(run), "element": "Ag",
                                   "system": str(spec)}))
    assert cli.main(["entropy", "-c", str(cfg)]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert rep["m"] == 12 and rep["m_source"] == "spec"
    assert rep["sieve_frames"] == 100


@pytest.mark.parametrize("cmd", ["entropy", "diagnose"])
def test_a_malformed_system_spec_is_one_line_not_a_traceback(tmp_path, cmd):
    """A spec carrying a removed key is a refusal like any other config error: one line
    on stderr naming the key, a non-zero exit, no traceback -- under both commands."""
    run, _ = _unprepared_tiny_run(tmp_path)
    spec = tmp_path / "system.yaml"
    spec.write_text(yaml.safe_dump({
        "name": "tiny", "data_root": ".", "timestep_fs": 10, "type_map": {1: 47, 2: 53},
        "cell_mult": 2, "phases": {"hcp": {"files": ["x.dump"]}}}))
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"run_dir": str(run), "element": "Ag",
                                   "system": str(spec), "phase": "hcp"}))
    r = _run(cmd, "-c", str(cfg))
    assert r.returncode != 0
    assert "Traceback" not in r.stderr, r.stderr
    err = [line for line in r.stderr.splitlines() if line.strip()]
    assert len(err) == 1 and err[0].startswith(f"entrovamp {cmd}: "), r.stderr
    assert "cell_mult" in err[0]


# --- the help a newcomer reads, and the refusals they meet first -------------------

def test_the_help_says_what_each_subcommand_does_and_where_to_start():
    """`entrovamp --help` gives the pipeline's order and the quickstart, and each
    subcommand's line says what it does (not "<name> from a YAML config")."""
    out = _run("--help")
    assert out.returncode == 0
    text = " ".join(out.stdout.split())
    assert "train -> encode -> entropy -> diagnose" in text
    assert "experiments/quickstart/" in text
    for sub in ("train", "encode", "entropy", "diagnose", "svib", "export-cv", "plumed",
                "deck"):
        assert f"{sub} from a YAML config" not in text, sub
    # the --set example is a key the quickstart's train config reads
    assert "--set training.max_epochs=2" in text
    train = yaml.safe_load((REPO / "experiments" / "quickstart" / "configs" /
                            "train.yaml").read_text())
    assert "max_epochs" in train["training"]


@pytest.mark.parametrize("sub", ["train", "encode", "entropy", "diagnose", "svib",
                                 "export-cv", "plumed", "deck"])
def test_each_subcommand_help_names_a_committed_config_to_start_from(sub):
    import re
    out = _run(sub, "--help")
    assert out.returncode == 0, out.stderr
    text = " ".join(out.stdout.split())
    configs = re.findall(r"(experiments/[\w./-]+?\.yaml)", text)
    assert configs, (sub, text)
    for rel in configs:
        assert (REPO / rel).is_file(), (sub, rel)


@pytest.mark.parametrize("sub,step", [
    ("train", "experiments/quickstart/run/01_train.sh"),
    ("encode", "experiments/quickstart/run/02_encode.sh"),
    ("entropy", "experiments/quickstart/run/03_entropy.sh"),
    ("diagnose", "experiments/quickstart/run/04_diagnose.sh"),
    ("export-cv", "experiments/es_agi/run/03_export.sh")])
def test_an_example_that_does_not_run_alone_names_the_step_that_runs_it(sub, step):
    """`entrovamp train -c experiments/quickstart/configs/train.yaml` fails as written
    (01_train.sh links the dump it reads); encode, entropy and diagnose need a value their
    step sets, and es_agi's export needs the joint dataset. Each help says which
    step script runs its example, and that script runs this subcommand on that config."""
    import re
    text = " ".join(_run(sub, "--help").stdout.split())
    assert f"as run by {step}" in text, (sub, text)
    config = re.findall(r"Examples?: (experiments/[\w./-]+?\.yaml)", text)[0]
    script = (REPO / step).read_text()
    assert f"entrovamp.cli {sub}" in script or f"entrovamp {sub}" in script, step
    assert f"configs/{Path(config).name}" in script, (step, config)
    assert config.startswith(step.split("/run/")[0] + "/configs/"), (step, config)


def test_plumed_names_an_example_that_exists_and_svib_says_no_history():
    """`plumed -c`'s help says "the description names an example", and the description
    names one that exists; `svib --kind` states its default and no date."""
    plumed = " ".join(_run("plumed", "--help").stdout.split())
    assert "the description names an example" in plumed
    assert "Example: the plumed: block of experiments/es_agi/configs/deck_halpha.yaml" \
        in plumed
    deck = yaml.safe_load((REPO / "experiments/es_agi/configs/deck_halpha.yaml").read_text())
    assert isinstance(deck["plumed"], dict) and deck["out"]
    svib = " ".join(_run("svib", "--help").stdout.split())
    assert "2026" not in svib and "before" not in svib, svib
    # deck's examples write out: relative to the working directory: run from the experiment
    deck = " ".join(_run("deck", "--help").stdout.split())
    assert "run from experiments/es_agi/ (entrovamp deck -c configs/deck_halpha.yaml)" in deck
    assert "(default: classical)" in svib
    # its config example reads the dump 01_train.sh links and writes under _work/
    assert ("experiments/quickstart/configs/svib_hcp.yaml, run from experiments/quickstart/"
            " with ENTROVAMP_DATA=_work/data") in svib


def test_the_module_docstring_names_the_script_that_calls_encode():
    """It used to say no run/ script calls `encode`; the quickstart's step 2 does."""
    from entrovamp import cli
    assert "No ``run/`` script calls it" not in cli.__doc__
    assert "experiments/quickstart/run/02_encode.sh" in cli.__doc__
    assert "entrovamp.cli encode" in (REPO / "experiments" / "quickstart" / "run" /
                                      "02_encode.sh").read_text()


def _spec_with_phase(tmp_path, phase="cscl"):
    spec = tmp_path / "system.yaml"
    spec.write_text(yaml.safe_dump({
        "name": "toy", "data_root": ".", "timestep_fs": 10, "type_map": {1: 47, 2: 53},
        "sieve_frames": 100, "phases": {phase: {"files": ["x.dump"],
                                                "first_shell_cn": {"Ag": 12}}}}))
    return spec


@pytest.mark.parametrize("cmd", ["entropy", "diagnose"])
def test_a_phase_the_spec_lacks_is_one_line_not_a_traceback(tmp_path, cmd):
    """Renaming the phase in system.yaml but not in a config used to end in a KeyError
    traceback from the spec; now one line names both and what to rename."""
    run, _ = _unprepared_tiny_run(tmp_path)
    cfg = tmp_path / "c.yaml"
    cfg.write_text(yaml.safe_dump({"run_dir": str(run), "element": "Ag",
                                   "system": str(_spec_with_phase(tmp_path)),
                                   "phase": "hcp"}))
    r = _run(cmd, "-c", str(cfg))
    assert r.returncode != 0
    assert "Traceback" not in r.stderr, r.stderr
    err = [line for line in r.stderr.splitlines() if line.strip()]
    assert len(err) == 1 and err[0].startswith(f"entrovamp {cmd}: "), r.stderr
    assert "'hcp'" in err[0] and "['cscl']" in err[0]


def test_train_refuses_a_phase_the_spec_lacks_before_training(tmp_path, monkeypatch):
    from entrovamp import cli

    def never(*a, **k):
        raise AssertionError("training started")
    monkeypatch.setattr("entrovamp.train.run_training", never)
    with pytest.raises(SystemExit) as exc:
        cli._train({"system": str(_spec_with_phase(tmp_path)), "phase": "hcp"},
                   tmp_path / "train.yaml")
    assert str(exc.value).startswith("entrovamp train: ")
    assert "'hcp'" in str(exc.value) and "['cscl']" in str(exc.value)


@pytest.mark.parametrize("raised,needle", [
    (FileNotFoundError("[Errno 2] No such file or directory: 'd/traj.dump'"),
     "d/traj.dump"),
    (ValueError("num_samples should be a positive integer value, but got "
                "num_samples=0"), "train: no training pair: data.lag (in frames) must be "
                                  "shorter")])
def test_train_turns_a_refusal_into_one_line(tmp_path, monkeypatch, raised, needle):
    """A dump not where the config says, or a lag no training pair fits in: one line
    (the second with what to change), as encode, entropy and diagnose already do."""
    from entrovamp import cli

    def boom(*a, **k):
        raise raised
    monkeypatch.setattr("entrovamp.train.run_training", boom)
    with pytest.raises(SystemExit) as exc:
        cli._train({}, tmp_path / "train.yaml")
    assert str(exc.value).startswith("entrovamp train: ") and needle in str(exc.value)


def test_train_says_in_one_line_which_type_the_type_map_lacks(tmp_path, monkeypatch):
    """The quickstart's train config on a dump with a type system.yaml does not name:
    the parser's refusal reaches the user as one line, not `KeyError: 2`."""
    exp = tmp_path / "exp"
    (exp / "configs").mkdir(parents=True)
    lines = []
    for i in range(4):
        lines += ["ITEM: TIMESTEP", str(i), "ITEM: NUMBER OF ATOMS", "2",
                  "ITEM: BOX BOUNDS pp pp pp", "0 10", "0 10", "0 10",
                  "ITEM: ATOMS id type xu yu zu", "1 1 1.0 1.0 1.0", "2 2 5.0 5.0 5.0"]
    (tmp_path / "traj.dump").write_text("\n".join(lines) + "\n")
    (exp / "system.yaml").write_text(yaml.safe_dump({
        "name": "toy", "data_root": ".", "timestep_fs": 10, "type_map": {1: 47},
        "phases": {"hcp": {"files": ["traj.dump"]}}}))
    cfg = yaml.safe_load((REPO / "experiments" / "quickstart" / "configs" /
                          "train.yaml").read_text())
    cfg["checkpoint_dir"] = str(tmp_path / "ck")
    (exp / "configs" / "train.yaml").write_text(yaml.safe_dump(cfg))
    monkeypatch.setenv("ENTROVAMP_DATA", str(tmp_path))
    monkeypatch.chdir(exp)
    from entrovamp import cli
    with pytest.raises(SystemExit) as exc:
        cli.main(["train", "-c", str(exp / "configs" / "train.yaml")])
    msg = str(exc.value)
    assert msg.startswith("entrovamp train: LAMMPS type(s) [2] have no element"), msg
    assert "system.yaml's type_map" in msg and "\n" not in msg


def test_a_programming_error_in_training_keeps_its_traceback(tmp_path, monkeypatch):
    from entrovamp import cli

    def boom(*a, **k):
        raise TypeError("a bug")
    monkeypatch.setattr("entrovamp.train.run_training", boom)
    with pytest.raises(TypeError, match="a bug"):
        cli._train({}, tmp_path / "train.yaml")
