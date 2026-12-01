"""Load an enhanced-sampling experiment's ``analysis/`` module by file path.

RULING: ``experiments/`` is not a package and must not become one (no
``__init__.py`` above ``analysis/``, no ``sys.path`` shim). An experiment's analysis
code is imported the way a reader would run it -- as the file it is -- so a test
cannot pass through a package-relative import the scripts themselves never use.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

EXPERIMENTS = Path(__file__).resolve().parents[1] / "experiments"


def load_analysis(experiment: str, module: str):
    """``experiments/<experiment>/analysis/<module>.py`` as a module object.

    Registered in ``sys.modules`` under ``<experiment>.analysis.<module>`` so that a
    module importing a sibling (``census`` -> ``acna``) through this same helper
    gets the one copy, and a second call returns it.
    """
    name = f"{experiment}.analysis.{module}"
    if name in sys.modules:
        return sys.modules[name]
    path = EXPERIMENTS / experiment / "analysis" / f"{module}.py"
    if not path.is_file():
        raise FileNotFoundError(f"no analysis module {path}")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod
