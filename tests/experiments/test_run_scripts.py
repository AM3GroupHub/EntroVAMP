"""Every committed ``run/`` script must at least be able to start.

Nothing in this suite used to look at `experiments/*/run/*.sh` at all, and a
scaffold review found the consequence: `entropy_agi/run/03_analyze.sh` called
`python -m entrovamp.cli entropy "configs/entropy_${ph}.yaml"`, which exits 2 with
"the following arguments are required: -c/--config" -- every subcommand's parser
takes the config as an OPTION, not a positional (`src/entrovamp/cli.py`'s
``sp.add_argument("-c", "--config", required=True)``). The same call had been copied
into `entropy_agi/run/02_train.sh`, so the committed scripts were dead on their first
real line of work. A README cannot catch
that; only a check that runs over the scripts can.

Two gates, both static -- nothing here executes a script or touches data:

1. ``bash -n`` on every committed `run/` script: syntax only, but it
   is what catches an unclosed quote or heredoc in a file nobody runs on a laptop.
2. every ``entrovamp.cli``/``entrovamp`` invocation passes ``-c``/``--config``, and
   names a subcommand the CLI actually has.

As in tests/experiments/test_experiment_contract.py, the CHECKER is tested too, against the exact
pre-fix lines from the three broken scripts. Without that, this file would pass for as
long as the scripts happen to be right and would keep passing if the checker rotted.
"""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from entrovamp.cli import SUBCOMMANDS

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO / "experiments"

BASH = shutil.which("bash")


def _committed_scripts() -> list[Path]:
    """Every shell script under an experiment's run/ slot, .sh and .pbs alike."""
    out: list[Path] = []
    if not EXPERIMENTS.is_dir():
        return out
    for exp in sorted(EXPERIMENTS.iterdir()):
        run = exp / "run"
        if run.is_dir():
            out += sorted(p for p in run.rglob("*")
                          if p.is_file() and p.suffix in (".sh", ".pbs"))
    return out


def _logical_lines(text: str) -> list[str]:
    """Join backslash continuations, so a call split over lines is seen whole.

    A pipeline written as

        python -m entrovamp.cli entropy \\
            -c configs/x.yaml

    is one command, and checking its first physical line alone would report a false
    missing -c.
    """
    joined = text.replace("\\\n", " ")
    return joined.splitlines()


#: An actual invocation of this package's CLI: ``python -m entrovamp.cli <sub>``, the
#: same with a ``$PY``/``$PYTHON``-style interpreter variable in place of the literal
#: ``python`` (quoted or braced or not: ``"$PY"``, ``$PYTHON``, ``${PY}``), or a bare
#: ``entrovamp <sub>`` at the start of a command. Deliberately NOT a plain search for
#: the string "entrovamp.cli": the scripts explain the CLI in comments and in printed
#: NOTEs, and prose is not a call.
CALL = re.compile(
    r"(?:(?:python[\w.]*|\"?\$\{?[A-Za-z_]\w*\}?\"?)\s+-m\s+entrovamp\.cli"
    r"|(?:^|[;&|(]\s*)entrovamp)\s+(?=\S)")
#: Where one command ends, so flags belonging to the NEXT command -- or to a trailing
#: `#` comment -- are not credited to this one.
END = re.compile(r"(?:\|\||&&|[;|&]|#)")


def check_cli_calls(text: str) -> list[str]:
    """Problems with the ``entrovamp`` CLI invocations in one script's source."""
    problems = []
    for line in _logical_lines(text):
        if line.lstrip().startswith("#"):
            continue
        for match in CALL.finditer(line):
            rest = line[match.start():]
            cut = END.search(rest, match.end() - match.start())
            command = rest[:cut.start()] if cut else rest
            tokens = command.split()
            # `svib` alone has a second way in: trajectory files with -T and --dt-fs
            # (`entrovamp svib TRAJ -T K --dt-fs FS`), which takes no config at all.
            trajectory_mode = ("svib" in tokens and "-T" in tokens
                               and "--dt-fs" in tokens)
            if not trajectory_mode and not any(
                    t in ("-c", "--config") or t.startswith("--config=")
                    for t in tokens):
                problems.append(
                    f"entrovamp CLI call without -c/--config (exits 2): "
                    f"{command.strip()}")
            if not [t for t in tokens if t in SUBCOMMANDS]:
                problems.append(
                    f"entrovamp CLI call names no known subcommand "
                    f"{SUBCOMMANDS}: {command.strip()}")
    return problems


# --------------------------------------------------------------------------
# 1. the real scripts
# --------------------------------------------------------------------------

def test_there_are_run_scripts_to_check():
    """An empty list would make everything below vacuously green."""
    assert _committed_scripts(), "no experiments/*/run scripts found to check"


@pytest.mark.skipif(BASH is None, reason="no bash on PATH")
def test_every_run_script_parses():
    """`bash -n`: parse, do not execute. Nothing is run and no data is touched."""
    failures = {}
    for script in _committed_scripts():
        proc = subprocess.run([BASH, "-n", str(script)],
                              capture_output=True, text=True)
        if proc.returncode != 0:
            failures[str(script.relative_to(REPO))] = proc.stderr.strip()
    assert not failures, "\n".join(f"{k}: {v}" for k, v in failures.items())


def test_every_entrovamp_cli_call_passes_a_config():
    failures = {}
    for script in _committed_scripts():
        problems = check_cli_calls(script.read_text())
        if problems:
            failures[str(script.relative_to(REPO))] = problems
    assert not failures, "\n".join(
        f"{name}:\n  " + "\n  ".join(ps) for name, ps in failures.items())


def _md_scripts() -> list[Path]:
    """The job scripts of md/<system>/code/: how the paper's MD was generated (the
    campaigns' transcribed launchers, md/es/*/code/biased/, and copied ones,
    md/es/*/code/unbiased/)."""
    return sorted(p for p in (REPO / "md").rglob("*")
                  if p.is_file() and p.suffix in (".sh", ".pbs") and "code" in p.parts)


def test_every_md_job_script_parses_and_calls_no_entrovamp_cli():
    """`bash -n` on md/'s job scripts too, and no CLI call: they are production MD,
    LAMMPS and PBS."""
    scripts = _md_scripts()
    assert {p.parent.name for p in scripts} >= {"biased", "unbiased"}
    failures = {}
    for script in scripts:
        proc = subprocess.run([BASH, "-n", str(script)], capture_output=True, text=True)
        calls = [m.group(0) for line in _logical_lines(script.read_text())
                 if not line.lstrip().startswith("#") for m in CALL.finditer(line)]
        if proc.returncode != 0 or calls:
            failures[str(script.relative_to(REPO))] = proc.stderr.strip() or calls
    assert not failures, failures


def test_the_cli_really_rejects_a_positional_config():
    """The premise of the check above, asserted rather than assumed: if the CLI ever
    grows a positional config, this test fails and the checker can be relaxed on
    purpose instead of by accident."""
    from entrovamp.cli import main
    with pytest.raises(SystemExit) as exc:
        main(["entropy", "some/config.yaml"])
    assert exc.value.code == 2


# --------------------------------------------------------------------------
# 2. the checker, against the exact pre-fix lines
# --------------------------------------------------------------------------

BROKEN = [
    # entropy_agi/run/03_analyze.sh:15
    '    python -m entrovamp.cli entropy "configs/entropy_${ph}.yaml"',
    # entropy_agi/run/02_train.sh:16
    '    python -m entrovamp.cli train "$cfg"',
    # adversarial (R2a): a trailing comment must not credit an unrelated "-c" token
    # to the real call -- the call itself has no config flag.
    "python -m entrovamp.cli entropy configs/x.yaml  # forgot -c here",
    # adversarial (R2b): a $VAR-style interpreter in place of the literal "python"
    # must still be recognised as a call, so the missing -c is still caught.
    '"$PY" -m entrovamp.cli entropy configs/x.yaml',
    "$PYTHON -m entrovamp.cli entropy configs/x.yaml",
    # svib's trajectory mode needs BOTH -T and --dt-fs; without them it is neither mode
    '"$PY" -m entrovamp.cli svib "$INPUT_DUMP" -T 400',
    '"$PY" -m entrovamp.cli svib configs/svib.yaml',
]

FIXED = [
    "python -m entrovamp.cli entropy -c configs/entropy_alpha.yaml",
    '    python -m entrovamp.cli entropy -c "configs/entropy_${ph}.yaml"',
    '    python -m entrovamp.cli train -c "$cfg"',
    "python -m entrovamp.cli entropy --config=configs/x.yaml",
    "python -m entrovamp.cli entropy \\\n    -c configs/x.yaml",
    # a trailing comment after a correct call must not be mistaken for part of it
    "python -m entrovamp.cli entropy -c configs/x.yaml  # note",
    # $VAR-style interpreters, quoted/braced/unquoted, with -c present
    '"$PY" -m entrovamp.cli entropy -c configs/x.yaml',
    "$PYTHON -m entrovamp.cli entropy -c configs/x.yaml",
    "${PY} -m entrovamp.cli entropy -c configs/x.yaml",
    # svib straight from a trajectory: no config, -T and --dt-fs instead
    '"$PY" -m entrovamp.cli svib "$INPUT_DUMP" -T 400 --dt-fs 10 \\\n'
    '    --system system.yaml --out "$WORK/svib.json"',
]


@pytest.mark.parametrize("line", BROKEN)
def test_the_checker_catches_a_missing_config_flag(line):
    problems = check_cli_calls(line + "\n")
    assert any("-c/--config" in p for p in problems), line


@pytest.mark.parametrize("line", FIXED)
def test_the_checker_passes_a_correct_call(line):
    assert check_cli_calls(line + "\n") == [], line


def test_the_checker_catches_an_unknown_subcommand():
    """`svib` used to be the example here, because the CLI did not have it. It does
    now (and `diagnose` with it), so the example has to be a name the CLI really does
    not know -- otherwise this test would pass by naming a real subcommand and would
    stop checking anything."""
    assert "vdos" not in SUBCOMMANDS, "pick another name the CLI does not have"
    problems = check_cli_calls("python -m entrovamp.cli vdos -c configs/vdos.yaml\n")
    assert any("subcommand" in p for p in problems)
    # and the two that were missing when this file was written are now known
    assert check_cli_calls("python -m entrovamp.cli svib -c configs/svib.yaml\n") == []
    assert check_cli_calls("python -m entrovamp.cli diagnose -c configs/d.yaml\n") == []


def test_the_checker_ignores_a_prose_mention():
    """A run script's header names the CLI in prose, and a heredoc NOTE prints it. A
    comment that mentions entrovamp.cli is not a call and must not be reported."""
    text = ("# entrovamp.cli has no 'vdos' subcommand (train | encode | entropy)\n"
            "echo \"see entrovamp.cli --help\"\n")
    assert check_cli_calls(text) == []
