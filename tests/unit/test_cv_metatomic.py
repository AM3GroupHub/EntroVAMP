"""The metatomic export: the one path PLUMED actually loads.

`tests/unit/test_cv.py` checks that a TorchScript export reproduces the Python value.
That is a different question from the one the enhanced-sampling paper depends on,
which is whether metatomic accepts the wrapper at all -- and until 2026-09-21 it
did not: `export_metatomic` had never been run against a real metatomic, and the
first attempt died on metatomic's signature check (see
`entrovamp/cv/metatomic_wrapper.py` for both failure modes and why the class is a
module).

Most of this file is therefore STATIC: the two properties that broke are visible
in the source text, so they can be pinned in an environment that has no metatomic
-- which is the environment this suite runs in. The one dynamic test needs
metatomic-torch, which env/setup_env.sh installs, so it is deliberately NOT
registered in conftest.ALLOWED_SKIPS: a skip there fails the session.
"""
import ast
import re
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from entrovamp.cv import EncoderLogits, SoftmaxEntropyCV
from entrovamp.cv.export import export_metatomic
from entrovamp.models import PerSiteVAMPNet

WRAPPER = Path(__file__).parents[2] / "src" / "entrovamp" / "cv" / "metatomic_wrapper.py"

HAVE_METATOMIC = True
try:
    import metatomic.torch  # noqa: F401
except ImportError:
    HAVE_METATOMIC = False


def _cv(n=8, k=3):
    torch.manual_seed(0)
    m = PerSiteVAMPNet({
        "atomic_numbers": torch.tensor([13] * n, dtype=torch.long),
        "num_states_per_element": {"Al": k},
        "get": {"dim": 16, "num_heads": 2, "n_layers": 1, "num_rbf": 8,
                "max_radius": 5.0},
    }).double().eval()
    return SoftmaxEntropyCV(EncoderLogits(m.encoder, m.head, symbol="Al"),
                            n_states=k).double().eval()


# ── the two things that broke, pinned in source text ─────────────────────
def test_the_wrapper_module_keeps_its_annotations_evaluated():
    """PEP 563 breaks metatomic's signature check, not just TorchScript.

    metatomic compares `forward.__annotations__` against the real `List[System]`
    object (metatomic/torch/model.py::_check_annotation_python). Under
    `from __future__ import annotations` it sees `List[ForwardRef('System')]` and
    every export fails with "`systems` argument must be a list of metatomic
    `System`, not `List['System']`". Measured, not guessed.
    """
    assert not re.search(r"^from __future__ import annotations",
                         WRAPPER.read_text(), re.MULTILINE)


def test_the_wrapper_annotations_are_bare_names_not_strings():
    """The second half of the same trap: quoting the names by hand is equivalent.

    `List["System"]` produces exactly the ForwardRef the check rejects, so the
    annotations must name the imported classes directly.

    Parsed with `ast` rather than sliced out of the source text: a text window
    ("everything up to `index('->') + 40`") is a hostage to formatting -- a
    longer line, a reordered argument, or a reflowed signature moves the cutoff
    without changing what is being asserted. Walking the actual annotation
    nodes of the `forward` FunctionDef asserts the same thing (no annotation
    contains a quoted/string forward reference) regardless of how the
    signature is laid out on disk.
    """
    tree = ast.parse(WRAPPER.read_text())
    forward = next(node for node in ast.walk(tree)
                  if isinstance(node, ast.FunctionDef) and node.name == "forward")
    annotations = [forward.returns] + [a.annotation for a in forward.args.args]
    for ann in annotations:
        if ann is None:
            continue
        for node in ast.walk(ann):
            assert not (isinstance(node, ast.Constant) and isinstance(node.value, str)), (
                f"quoted (string) forward reference in forward()'s annotations: "
                f"{ast.dump(ann)}")


def test_the_wrapper_class_lives_at_module_level():
    """TorchScript resolves annotation names against the DEFINING module globals.

    The class used to be built inside `export._scalar_wrapper`, where `System`
    is an enclosing-function local; scripting it then failed with
    `Unknown type name 'System'` however the annotation was written. A
    module-level class with module-level imports is the fix, so the laziness has
    to come from not importing this module -- which is what
    `_scalar_wrapper` does.
    """
    src = WRAPPER.read_text()
    assert re.search(r"^class ScalarModel\(", src, re.MULTILINE)
    assert re.search(r"^from metatomic\.torch import ", src, re.MULTILINE)
    export_src = (WRAPPER.parent / "export.py").read_text()
    assert "from .metatomic_wrapper import ScalarModel" in export_src
    assert re.search(r"^(from|import) metat", export_src, re.MULTILINE) is None


def test_missing_metatomic_points_at_the_environment_doc(monkeypatch):
    """The entry point, not only the helper, must carry the actionable message.

    `export_metatomic` used to import metatomic at the top of its own body, so a
    user without the PLUMED stack got a bare
    `ModuleNotFoundError: No module named 'metatomic'` with no hint that the
    dependency is deliberate. Simulated here by poisoning the module cache, so
    this runs in an environment that HAS metatomic as well as one that does not.
    """
    monkeypatch.setitem(sys.modules, "entrovamp.cv.metatomic_wrapper", None)
    with pytest.raises(ImportError, match=r"docs/env_es\.md"):
        export_metatomic(_cv(), "unused.pt", atomic_types=[13])


# ── the real thing, where metatomic exists ───────────────────────────────
@pytest.mark.skipif(not HAVE_METATOMIC,
                    reason="needs metatomic-torch, which is not importable here. "
                           "env/setup_env.sh installs it, so this interpreter was not "
                           "built by that recipe; the skip is deliberately NOT "
                           "registered in conftest.ALLOWED_SKIPS.")
def test_the_exported_metatomic_model_reproduces_the_python_value(tmp_path):
    from metatomic.torch import (ModelEvaluationOptions, ModelOutput, System,
                                 load_atomistic_model)
    cv = _cv()
    out = export_metatomic(cv, tmp_path / "cv.pt", atomic_types=[13])
    model = load_atomistic_model(str(out))

    rng = np.random.default_rng(0)
    pos = torch.tensor(rng.random((8, 3)) * 8.0, dtype=torch.float64)
    cell = torch.eye(3, dtype=torch.float64) * 8.0
    system = System(types=torch.full((8,), 13, dtype=torch.int32), positions=pos,
                    cell=cell, pbc=torch.tensor([True, True, True]))
    options = ModelEvaluationOptions(
        length_unit="angstrom",
        outputs={"features": ModelOutput(quantity="", unit="", sample_kind="system")})
    got = model([system], options, False)["features"].block().values.item()
    with torch.no_grad():
        assert got == pytest.approx(cv(pos, cell).item(), abs=1e-12)
