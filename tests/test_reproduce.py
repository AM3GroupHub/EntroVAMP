"""Every experiment's one entry, ``run/reproduce.sh``: --help, --check, --dry-run, the stop.

Run bare, as a user with a fresh clone runs them: on a copy of the repository's tracked
experiments/, scripts/, md/, data/ and env/ (no md/ link, no run folder), with every
ENTROVAMP_* variable unset and no GPU visible; nothing is launched (no step runs but stubs).
"""
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
EXPERIMENTS = ("quickstart", "entropy_agi", "entropy_lps", "es_agi")
COPIED = ("experiments", "scripts", "md", "data", "env")
#: the own-data route of the two entropy experiments (OWN_DATA=1, scripts/own_data.sh)
OWN = ["02_train", "02_encode", "03_analyze", "04_diagnose", "04_svib"]
#: the routes of each entry, the first the default, and the step scripts each runs in order
ROUTES = {
    "quickstart": {"default": ["01_train", "02_encode", "03_entropy", "04_diagnose",
                               "05_svib", "06_check"]},
    "entropy_agi": {"default": OWN},
    "entropy_lps": {"default": OWN},
    "es_agi": {"default": ["01_fetch", "04_deck", "07_md", "10_analyze_run"],
               "latent": ["01_fetch", "08_mliap_latent", "09_md_latent", "10_analyze_run"],
               "demo": ["10_analyze_run"]},
}


GPU = "a CUDA GPU the steps' Python sees (torch.cuda.is_available())"
ENGINE_PY = "the engine's Python imports lammps and torch"


def expected_missing(exp: str, root: Path) -> set[str]:
    """The `missing:` lines' WHAT of `--check` on the default route, in a bare clone: for the
    enhanced sampling the engine, its Python, the potential, a GPU."""
    data = "ENTROVAMP_DATA: the data root holding your own trajectories"
    lmp = "ENTROVAMP_LMP: the MD engine (LAMMPS with KOKKOS, ML-IAP, PYTHON, PLUMED)"
    return {
        "quickstart": set(),
        "entropy_agi": {data, GPU},
        "entropy_lps": {data, GPU},
        "es_agi": {lmp, ENGINE_PY, GPU, "ENTROVAMP_POTENTIAL: the MACE-MH-1 matpes-r2scan "
                                        "ML-IAP export (not shipped)"},
    }[exp]


def _bare_env() -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("ENTROVAMP_", "MLIAPPY_", "PYTHONHOME", "VIRTUAL_ENV"))
           and k not in ("RUNS_OUT", "ENV_SETUP", "CV_DIR", "DECK_DIR", "INPUT_DUMP",
                         "LATENT_MODEL", "MLIAP_OUT", "NSTEPS", "NTHERMO", "PYTHON")}
    env["PATH"] = f"{Path(sys.executable).parent}{os.pathsep}{env.get('PATH', '')}"
    env["PYTHONPATH"] = str(REPO / "src")
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    return env


def _tracked(paths) -> list[str] | None:
    try:
        # tracked, and new files not ignored: what a clone of this tree once committed holds
        out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others",
                              "--exclude-standard", *paths], cwd=REPO,
                             capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return [p for p in out.decode().split("\0") if p]


def _copy_bare(dest: Path, extra: tuple = ()) -> Path:
    """The tracked files of COPIED (a fresh clone's), or the folders without links and
    git-ignored outputs when this is not a git checkout."""
    files = _tracked(COPIED + extra)
    if files is None:
        for top in COPIED + extra:
            shutil.copytree(REPO / top, dest / top, symlinks=True, ignore=shutil.ignore_patterns(
                "_*", "diagnose", "results_map.yaml", "__pycache__", "cache"))
        return dest
    for rel in files:
        src = REPO / rel
        if src.is_file():
            (dest / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest / rel)
    return dest


@pytest.fixture(scope="module")
def bare(tmp_path_factory) -> Path:
    return _copy_bare(tmp_path_factory.mktemp("clone"))


def run(root: Path, exp: str, *args, env=None) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", f"experiments/{exp}/run/reproduce.sh", *args], cwd=root,
                          env=env or _bare_env(), capture_output=True, text=True,
                          timeout=600)


def _snapshot(root: Path) -> dict:
    return {str(p.relative_to(root)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in root.rglob("*") if p.is_file() or p.is_symlink()}


def _outside_outputs(paths, exp: str) -> list[str]:
    """Paths not under the experiment's git-ignored output folders (experiments/*/_*/)."""
    return [p for p in paths
            if not re.match(rf"experiments/{exp}/_[^/]+/", p)]


def unnamed_steps(root: Path, exp: str) -> list[str]:
    """The step scripts of run/ that --help does not name (a route runs it, or rp_skip)."""
    out = run(root, exp, "--help").stdout
    steps = sorted(p.name for p in (root / "experiments" / exp / "run").glob("[0-9][0-9]_*.sh"))
    assert steps
    return [s for s in steps if s not in out]


@pytest.mark.parametrize("exp", EXPERIMENTS)
def test_help_is_short_and_names_every_step_script(bare, exp):
    proc = run(bare, exp, "--help")
    assert proc.returncode == 0, proc.stderr
    lines = proc.stdout.splitlines()
    assert 0 < len(lines) <= 25, f"{len(lines)} lines:\n{proc.stdout}"
    unnamed = unnamed_steps(bare, exp)
    assert not unnamed, f"--help does not name {unnamed}: wire them in a route, or rp_skip"
    for route, wanted in ROUTES[exp].items():
        assert re.search(rf"^route {route}\b", proc.stdout, re.M), route


@pytest.mark.parametrize("exp", EXPERIMENTS)
def test_the_help_gives_a_range_example_the_experiment_has(bare, exp):
    """The shared help line's --from/--to example is a step of that entry's own routes
    (es_agi has no `04_svib`)."""
    text = run(bare, exp, "--help").stdout
    found = re.findall(r"--from/--to: a step \(([0-9][0-9]_[a-z_]+)\)", text)
    assert len(found) == 1, text
    assert any(found[0] in steps for steps in ROUTES[exp].values()), (exp, found)


@pytest.mark.parametrize("exp", EXPERIMENTS)
def test_help_names_only_artifacts_the_paper_has(bare, exp):
    """Every 'Fig. N' / 'Table SN' --help names is in figures/common/paper.py."""
    sys.path.insert(0, str(REPO / "figures" / "common"))
    try:
        import paper
    finally:
        sys.path.pop(0)
    names = {a.name for a in paper.ARTIFACTS}
    text = run(bare, exp, "--help").stdout
    cited = re.findall(r"((?:Extended Data )?Fig\.|Table) (S?\d+)", text)
    for kind, num in cited:
        assert f"{kind} {num}" in names, f"{exp} --help cites {kind} {num}"
    if exp not in ("quickstart",):
        assert cited, f"{exp} --help names no figure or table of the paper"
    else:                    # not in the paper: its help names no artifact of it
        assert not cited, f"{exp} is not in the paper, yet --help cites {cited}"


def test_a_step_that_no_route_runs_fails_the_help_test(tmp_path):
    """The guard above, against a step script added without being wired."""
    root = _copy_bare(tmp_path)
    new = root / "experiments" / "es_agi" / "run" / "11_new_step.sh"
    new.write_text("#!/usr/bin/env bash\necho new\n")
    assert unnamed_steps(root, "es_agi") == ["11_new_step.sh"]


def _check_lines(text: str) -> tuple[set[str], list[str]]:
    missing, bad = set(), []
    for line in text.splitlines():
        if line.startswith("missing: "):
            what, sep, how = line[len("missing: "):].partition(" -- ")
            if not sep or not how.strip():
                bad.append(line)
            missing.add(what)
    return missing, bad


@pytest.mark.parametrize("exp", EXPERIMENTS)
def test_check_in_a_bare_clone_lists_exactly_what_is_missing(bare, exp):
    before = _snapshot(bare)
    proc = run(bare, exp, "--check")
    missing, no_provider = _check_lines(proc.stdout)
    assert not no_provider, f"a missing line without its provider: {no_provider}"
    assert missing == expected_missing(exp, bare), proc.stdout + proc.stderr
    assert proc.returncode == (1 if missing else 0), proc.stdout
    changed = [p for p, v in _snapshot(bare).items() if before.get(p) != v]
    assert not _outside_outputs(changed, exp), changed


@pytest.mark.parametrize("exp,route", [(e, r) for e in EXPERIMENTS for r in ROUTES[e]
                                       if r not in ("default", "demo")])
def test_check_of_the_other_routes_in_a_bare_clone_fails_with_providers(bare, exp, route):
    proc = run(bare, exp, "--check", "--route", route)
    missing, no_provider = _check_lines(proc.stdout)
    assert proc.returncode == 1 and missing, proc.stdout + proc.stderr
    assert not no_provider, no_provider


def test_check_reads_the_launchs_own_dry_run(bare, tmp_path):
    """With the launch's variables set, --check runs `07_md.sh <arm> --dry-run` and reports
    its refusals, except those about what an earlier step of the route writes."""
    lmp = tmp_path / "lmp"
    lmp.write_text("#!/bin/sh\n")
    lmp.chmod(0o755)
    pot = tmp_path / "pot.pt"
    pot.write_text("not the campaign's\n")
    (tmp_path / "data").mkdir()
    (tmp_path / "cv").mkdir()
    # an engine's Python that answers the launcher's probe (scripts/es_launch.sh)
    py = tmp_path / "engine_python"
    py.write_text('#!/bin/sh\ncase "$*" in *lammps*) echo /fake; echo 3.12.0 ;; '
                  '*) echo /fake ;; esac\n')
    py.chmod(0o755)
    env = _bare_env() | {"ENTROVAMP_LMP": str(lmp), "ENTROVAMP_POTENTIAL": str(pot),
                         "ENTROVAMP_DATA": str(tmp_path / "data"), "CV_DIR": str(tmp_path / "cv"),
                         "MLIAPPY_PYTHON": str(py)}
    before = _snapshot(bare)
    proc = run(bare, "es_agi", "--check", env=env)
    refusals = [ln for ln in proc.stdout.splitlines() if ln.startswith("missing: the launch refuses:")]
    assert proc.returncode == 1
    assert any("has sha256" in ln for ln in refusals), proc.stdout
    assert not any("deck " in ln or "start configuration" in ln for ln in refusals), refusals
    # from step 07 on, the deck is a prerequisite: nothing earlier writes it
    later = run(bare, "es_agi", "--check", "--from", "7", env=env).stdout
    assert re.search(r"^missing: the launch refuses: deck .* missing", later, re.M), later
    assert _snapshot(bare) == before


def test_the_run_stops_before_any_step_when_a_prerequisite_is_missing(bare):
    """The preflight is the default: no step runs, the check is printed, exit 1."""
    before = _snapshot(bare)
    proc = run(bare, "es_agi")
    assert proc.returncode == 1
    assert "missing: " in proc.stdout and "== [" not in proc.stdout
    assert "nothing was run" in proc.stderr
    assert _snapshot(bare) == before


def _dry_steps(text: str) -> list[str]:
    return re.findall(r"bash \S*run/([0-9][0-9]_[a-z_]+|run_all)\.sh", text)


@pytest.mark.parametrize("exp,route", [(e, r) for e in EXPERIMENTS for r in ROUTES[e]])
def test_dry_run_prints_the_steps_of_each_route_in_order(bare, exp, route):
    before = _snapshot(bare)
    proc = run(bare, exp, "--dry-run", "--route", route)
    assert proc.returncode == 0, proc.stderr
    got = _dry_steps(proc.stdout)
    want = ROUTES[exp][route]
    if exp == "quickstart":
        assert got == ["run_all"], proc.stdout      # the whole route is run_all.sh
    else:
        assert got == want, proc.stdout
    assert _snapshot(bare) == before


def test_dry_run_with_a_range_runs_only_those_steps(bare):
    proc = run(bare, "quickstart", "--dry-run", "--from", "2", "--to", "4")
    assert _dry_steps(proc.stdout) == ["02_encode", "03_entropy", "04_diagnose"]
    proc = run(bare, "es_agi", "--dry-run", "--from", "7")
    assert _dry_steps(proc.stdout) == ["07_md", "10_analyze_run"]


def test_dry_run_passes_the_arm_and_the_run_folder(bare):
    out = run(bare, "es_agi", "--dry-run", "--arm", "path_hcp_s3").stdout
    assert re.search(r"run/07_md\.sh path_hcp_s3$", out, re.M), out
    assert re.search(r"run/10_analyze_run\.sh \S*_runs/es380_agi_path_hcp_s3 --plot", out), out
    out = run(bare, "es_agi", "--dry-run", "--route", "latent").stdout
    assert re.search(r"run/09_md_latent\.sh halpha_s1$", out, re.M), out
    assert "_runs/esml380mlp64_agi_halpha_s1 --plot" in out, out


def test_the_run_folder_prefixes_are_the_systems(bare):
    import yaml
    exp = bare / "experiments"
    assert yaml.safe_load((exp / "es_agi/system.yaml").read_text())["es"]["arm_prefix"] \
        == "es380_agi_"
    assert yaml.safe_load((exp / "es_agi/configs/mliap_latent.yaml").read_text())[
        "launch"]["run_prefix"] == "esml380mlp64_agi_"


@pytest.mark.parametrize("args", [["--route", "nope"], ["--from", "x"], ["--bogus"],
                                  ["--from", "20"]])
def test_a_bad_argument_is_refused_with_status_2(bare, args):
    proc = run(bare, "es_agi", *args)
    assert proc.returncode == 2 and "reproduce.sh:" in proc.stderr


@pytest.mark.parametrize("exp", EXPERIMENTS)
def test_a_failing_step_stops_the_chain_with_its_own_message(tmp_path, exp):
    root = _copy_bare(tmp_path)
    # the first route with two steps or more (entropy_lps's default has one)
    route, steps = next((r, s) for r, s in ROUTES[exp].items() if len(set(s)) > 1)
    run_dir = root / "experiments" / exp / "run"
    for i, step in enumerate(dict.fromkeys(steps)):
        body = (f'echo "stub {step} ran"\n' if i != 1 else
                f'echo "stub {step}: the step\'s own message" >&2\nexit 3\n')
        (run_dir / f"{step}.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\n" + body)
    before = _snapshot(root)
    proc = run(root, exp, "--no-check", "--route", route)
    assert proc.returncode == 3, proc.stdout + proc.stderr
    assert f"stub {steps[0]} ran" in proc.stdout
    assert f"stub {steps[1]}: the step's own message" in proc.stderr
    for later in steps[2:]:
        assert f"stub {later} ran" not in proc.stdout
    if exp != "quickstart":           # run_all.sh stops by itself (set -e)
        assert f"stopped at run/{steps[1]}.sh, exit status 3" in proc.stderr
        assert f"rerun from it with --from {steps[1]}" in proc.stderr
    else:
        assert "stopped at run/run_all.sh, exit status 3" in proc.stderr
        assert "rerun it" in proc.stderr and "--from run" not in proc.stderr
    changed = [p for p, v in _snapshot(root).items() if before.get(p) != v]
    assert not _outside_outputs(changed, exp), changed


#: a stub step: the two variables an entry sets per step, the script and its arguments
STUB = '#!/usr/bin/env bash\necho "stub RUNS_OUT=${RUNS_OUT-} OWN_DATA=${OWN_DATA-} $0 $*"\n'


def _stubbed(tmp_path: Path, exp: str) -> Path:
    root = _copy_bare(tmp_path)
    for script in (root / "experiments" / exp / "run").glob("*.sh"):
        if script.name not in ("reproduce.sh", "env.sh"):
            script.write_text(STUB)
    return root


def _call(line: str, root: Path) -> tuple:
    """(RUNS_OUT, OWN_DATA, script, args) of a dry-run command line or a stub's line, paths
    relative to the repository root (the folder both run from)."""
    rel = lambda w: w[len(str(root)) + 1:] if w.startswith(f"{root}/") else w   # noqa: E731
    words = line.split()
    env = {}
    while words and re.match(r"[A-Z_]+=", words[0]):
        k, _, v = words.pop(0).partition("=")
        env[k] = rel(v)
    if words and words[0] == "bash":
        words.pop(0)
    return (env.get("RUNS_OUT", ""), env.get("OWN_DATA", ""), rel(words[0]),
            tuple(rel(w) for w in words[1:]))


@pytest.mark.parametrize("exp,route", [(e, r) for e in EXPERIMENTS for r in ROUTES[e]])
def test_a_run_executes_exactly_the_dry_runs_commands(tmp_path, exp, route):
    """Dry run = run: each stub's environment, script and arguments equal the line --dry-run
    printed for it, in order."""
    root = _stubbed(tmp_path, exp)
    env = _bare_env() | {"MPLCONFIGDIR": str(tmp_path / "mpl")}
    dry = run(root, exp, "--dry-run", "--route", route, env=env)
    want = [_call(ln.strip(), root) for ln in dry.stdout.splitlines()
            if ln.startswith("  ") and "bash " in ln]
    proc = run(root, exp, "--no-check", "--route", route, env=env)
    assert proc.returncode == 0, proc.stderr
    got = [_call(ln[len("stub "):], root) for ln in proc.stdout.splitlines()
           if ln.startswith("stub ")]
    assert got == want and got, (got, want)


def test_a_chain_of_stubs_names_the_defaults_it_applied(tmp_path):
    root = _stubbed(tmp_path, "es_agi")
    proc = run(root, "es_agi", "--no-check")
    assert proc.returncode == 0, proc.stderr
    assert "done in" in proc.stdout
    # the defaults it applied, one line each, before the first step
    head = proc.stdout.split("== [1/")[0]
    assert "reproduce.sh: default for 07_md.sh: RUNS_OUT=experiments/es_agi/_runs " \
           "(you left RUNS_OUT unset)" in head, head


def test_a_range_names_a_step_and_one_mode_is_given(bare):
    out = run(bare, "entropy_agi", "--dry-run", "--from", "04_svib", "--to", "04_svib").stdout
    assert _dry_steps(out) == ["04_svib"], out
    out = run(bare, "entropy_agi", "--dry-run", "--from", "3", "--to", "04_diagnose").stdout
    assert _dry_steps(out) == ["03_analyze", "04_diagnose"], out
    assert re.search(r"^route default +02_train 02_encode 03_analyze 04_diagnose 04_svib:",
                     run(bare, "entropy_agi", "--help").stdout, re.M)
    for args in (["--check", "--dry-run"], ["--dry-run", "--check"], ["--help", "--check"],
                 ["--from", "05_nothing"]):
        proc = run(bare, "entropy_agi", *args)
        assert proc.returncode == 2 and "reproduce.sh:" in proc.stderr, args
    assert "exit: 0 done, 1 a prerequisite missing, 2 a bad argument" in \
        run(bare, "es_agi", "--help").stdout


def test_own_data_s_vib_of_lps_names_absolute_trajectory_files(bare, tmp_path):
    """The Li3PS4 train files are not under system.yaml's data_root: S_vib names them by
    absolute path, so a data root holding only Data/LPS_ISOEXP/ is enough."""
    files = tmp_path / "Data" / "LPS_ISOEXP" / "alpha_300K"
    files.mkdir(parents=True)
    for name in ("traj_t2.dump", "traj_c3.dump"):
        (files / name).write_text("")
    exp = bare / "experiments" / "entropy_lps"
    script = (f'HERE="{exp}"; PY=python; source "{bare}/scripts/own_data.sh"; '
              'own_svib_sets "$HERE/configs/train_alpha_Li_300K.yaml" alpha; '
              'printf "%s\\n" "${OWN_SETS[@]}"')
    env = _bare_env() | {"ENTROVAMP_DATA": str(tmp_path), "SVIB_SET": "skip_frames=0 a*b"}
    out = subprocess.run(["bash", "-c", script], cwd=tmp_path, env=env, capture_output=True,
                         text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    sets = out.stdout.splitlines()
    traj = next(s for s in sets if s.startswith("traj_file="))
    import yaml
    paths = yaml.safe_load(traj[len("traj_file="):])
    assert [Path(p) for p in paths] == [files / "traj_t2.dump", files / "traj_c3.dump"]
    assert "md_run=null" in sets and "a*b" in sets        # an override is not glob-expanded


def test_the_demo_route_draws_the_page_of_the_bundled_run(tmp_path):
    """es_agi --route demo: the analysis tool on data/tiny/es_agi_demo_run with the released
    checkpoint, no engine and no GPU; the record equals the demo's expected.json."""
    import json
    root = _copy_bare(tmp_path / "clone", ("figures",))   # the page reads figures/common
    env = _bare_env() | {"MPLCONFIGDIR": str(tmp_path / "mpl")}
    assert run(root, "es_agi", "--check", "--route", "demo", env=env).returncode == 0
    before = _snapshot(root)
    proc = run(root, "es_agi", "--route", "demo", env=env)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-2000:]
    changed = [p for p, v in _snapshot(root).items() if before.get(p) != v]
    assert not _outside_outputs(changed, "es_agi"), changed
    out = root / "experiments" / "es_agi" / "_reproduce"
    assert (out / "diagnosis_halpha_s2.png").is_file()      # the demo README's path
    record = json.loads((out / "one_run_es380_agi_halpha_s2.json").read_text())
    assert record == json.loads((root / "data/tiny/es_agi_demo_run/expected.json").read_text())
    assert "product: gamma" in proc.stdout


#: the own-data route of entropy_agi on the bundled 182-frame slice, shrunk as the quickstart
#: shrinks its training: a lag of 5 frames, two epochs of two batches, a small encoder
TINY_OWN = {
    "PHASES": "hcp",
    "TRAIN_SET": "data.lag=5 training.num_epochs=2 training.anneal_epochs=1 "
                 "training.lr_warmup_epochs=1 training.batch_size=16 training.num_workers=0 "
                 "training.limit_train_batches=2 training.limit_val_batches=1 "
                 "model.get.dim=16 model.get.n_layers=1 model.get.num_heads=2 model.get.num_rbf=8",
    "ENTROPY_SET": "sieve_frames=126",            # 0.6 + 0.1 of 182 frames, as the quickstart
    "DIAGNOSE_SET": "sieve_frames=126 lag_scan.lag_min=5",
    "SVIB_SET": "skip_frames=0",
}


@pytest.mark.parametrize("exp", ["entropy_agi", "entropy_lps"])
def test_the_own_data_route_is_the_whole_chain_into_reproduce(bare, exp):
    out = run(bare, exp, "--dry-run").stdout
    assert _dry_steps(out) == OWN, out
    lines = [ln for ln in out.splitlines() if "bash " in ln]
    assert all(ln.strip().startswith("OWN_DATA=1 bash ") for ln in lines), lines
    assert "_reproduce/" in out


def test_an_own_data_step_without_a_trained_model_says_so(bare, tmp_path):
    env = _bare_env() | {"OWN_DATA": "1", "PHASES": "hcp", "ENTROVAMP_DATA": str(tmp_path)}
    proc = subprocess.run(["bash", "experiments/entropy_agi/run/03_analyze.sh"], cwd=bare,
                          env=env, capture_output=True, text=True, timeout=120)
    assert proc.returncode != 0
    assert "no model recorded for hcp" in proc.stderr, proc.stderr


def _git(root: Path, *args) -> str:
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args],
                          cwd=root, capture_output=True, text=True, check=True).stdout


def test_the_own_data_route_runs_end_to_end_on_the_bundled_slice(tmp_path):
    """train -> encode -> S_config -> diagnosis -> S_vib through reproduce.sh, on the hcp
    slice placed as the user's own hcp dump; every output in git-ignored folders."""
    root = _copy_bare(tmp_path / "clone")
    shutil.copy2(REPO / ".gitignore", root / ".gitignore")
    _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "clone")
    data = tmp_path / "data" / "Data" / "AgI"
    data.mkdir(parents=True)
    (data / "hcp-AgI-NVT-400K.dump").symlink_to(REPO / "data/tiny/hcp-AgI-400K-slice.dump")
    env = _bare_env() | TINY_OWN | {"ENTROVAMP_DATA": str(tmp_path / "data"),
                                    "OMP_NUM_THREADS": "4", "MPLCONFIGDIR": str(tmp_path / "mpl")}
    check = run(root, "entropy_agi", "--check", env=env)
    assert _check_lines(check.stdout)[0] == {GPU}, check.stdout       # the slice is on CPU
    proc = run(root, "entropy_agi", "--no-check", env=env)
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
    out = root / "experiments" / "entropy_agi" / "_reproduce"
    for f in ("runs/hcp.ckpt", "traj/hcp.npz", "entropy_hcp.json",
              "diagnose/entropy_hcp.json", "svib_hcp.json"):
        assert (out / f).is_file(), f
    # 04_diagnose.sh's promise: the entropy is computed into its log, not skipped for want
    # of geometry
    assert json.loads((out / "diagnose/entropy_hcp.json").read_text())["entropy"]["status"] \
        == "computed"
    assert "NOT COMPUTED" not in (out / "diagnose/entropy_hcp.log").read_text()
    run_dir = Path((out / "runs" / "hcp.ckpt").read_text().strip()).parents[1]
    assert run_dir.parent.resolve() == (root / "checkpoints" / "agi").resolve()
    assert list((run_dir / "encode_cache").glob("encode_*.npz"))
    assert "own data: reported, not checked" in proc.stdout
    for step in OWN:
        assert f"run/{step}.sh" in proc.stdout
    assert _git(root, "status", "--porcelain", "--untracked-files=all") == ""
