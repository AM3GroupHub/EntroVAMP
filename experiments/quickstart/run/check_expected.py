"""Check a quickstart run against expected/quickstart.json: structure only, no value.

    python run/check_expected.py [EXPERIMENT_DIR]

Run by 06_check.sh, and loaded by path in tests/test_experiment_quickstart.py.
Prints one line per problem and exits 1 if there is any.
"""
import glob
import json
import math
import sys
from pathlib import Path


def _get(report: dict, dotted: str):
    value = report
    for part in dotted.split("."):
        value = value[part]
    return value


def check(here: Path) -> list[str]:
    """Problems with the run under ``here`` (the experiment directory); [] if none."""
    here = Path(here)
    expected = json.loads((here / "expected" / "quickstart.json").read_text())
    problems = [f"missing {f}" for f in expected["files"] if not (here / f).is_file()]
    if not glob.glob(str(here / expected["encode_cache_glob"])):
        problems.append(f"no encode cache matches {expected['encode_cache_glob']}")
    reports = {}
    for name in expected["keys"]:
        if (here / name).is_file():
            # strict JSON: a NaN would have to be written as null
            reports[name] = json.loads((here / name).read_text(),
                                       parse_constant=lambda c: math.nan)
    for name, keys in expected["keys"].items():
        problems += [f"{name}: no key {k!r}" for k in keys
                     if name in reports and k not in reports[name]]
    for name, keys in expected["finite"].items():
        for k in keys:
            try:
                v = float(_get(reports[name], k))
            except (KeyError, TypeError, ValueError):
                problems.append(f"{name}: {k} is missing or not a number")
                continue
            if not math.isfinite(v):
                problems.append(f"{name}: {k} = {v} is not finite")
    for name, a, op, b in expected["orderings"]:
        try:
            x, y = float(_get(reports[name], a)), float(_get(reports[name], b))
        except (KeyError, TypeError, ValueError):
            problems.append(f"{name}: cannot compare {a} {op} {b}")
            continue
        if not (x >= y if op == ">=" else x > y):
            problems.append(f"{name}: {a} = {x} is not {op} {b} = {y}")
    for name, k, want in expected["equal"]:
        try:
            got = _get(reports[name], k)
        except KeyError:
            got = None
        same = (got == want if not isinstance(want, float) else
                isinstance(got, (int, float)) and math.isclose(got, want, rel_tol=1e-9))
        if not same:
            problems.append(f"{name}: {k} is {got!r}, expected {want!r}")
    return problems


if __name__ == "__main__":
    where = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1]
    found = check(where)
    for p in found:
        print("  " + p)
    sys.exit(1 if found else 0)
