"""Export a collective variable for a simulation engine.

:func:`export_torchscript` writes a scripted module; :func:`export_metatomic` a metatomic
``AtomisticModel``, what PLUMED's METATOMIC action loads. metatomic is not a core dependency
(``docs/env_es.md``): it is imported inside the function.
"""
from pathlib import Path

import torch

# PLUMED's METATOMIC action requests the "features" output.
OUTPUT_NAME = "features"


def export_torchscript(module: torch.nn.Module, out_path: str | Path,
                       dtype: torch.dtype = torch.float64) -> Path:
    """Script a ``(positions (N,3), cell (3,3)) -> tensor`` module and save it to ``out_path``.

    The file's bytes differ from run to run (a fresh serialization id, mangled ``code/`` names); compare
    the CV's value, not the file's SHA-256.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    module = module.to(dtype).eval()
    torch.jit.script(module).save(str(out_path))
    return out_path


def _scalar_wrapper():
    """The metatomic wrapper class (:mod:`entrovamp.cv.metatomic_wrapper`), imported lazily."""
    try:
        from .metatomic_wrapper import ScalarModel
    except ImportError as exc:                       # pragma: no cover - env dependent
        raise ImportError(
            "metatomic/metatensor are needed to export a PLUMED-loadable model. "
            "They ship with a PLUMED built against metatomic rather than with "
            "this package; see docs/env_es.md. TorchScript export "
            "(export_torchscript) needs neither.") from exc
    return ScalarModel


def export_metatomic(module: torch.nn.Module, out_path: str | Path,
                     atomic_types: list[int], name: str = "entrovamp-cv",
                     description: str = "EntroVAMP scalar collective variable.",
                     interaction_range: float | None = None) -> Path:
    """Export a ``(pos (N,3) f64, cell (3,3) f64) -> 0-d f64`` CV as a metatomic model PLUMED can load.

    ``atomic_types``: the atomic numbers in the cell; ``interaction_range`` (Angstrom) defaults to the
    module's ``cutoff``, else 5.0.
    """
    # first, so that a missing metatomic gives the "see docs/env_es.md" message
    wrapper_cls = _scalar_wrapper()
    from metatomic.torch import (AtomisticModel, ModelCapabilities, ModelMetadata,
                                 ModelOutput)

    if interaction_range is None:
        inner = getattr(module, "encoder_logits", module)
        interaction_range = float(getattr(inner, "cutoff", 5.0))

    wrapper = wrapper_cls(module).eval()
    capabilities = ModelCapabilities(
        outputs={OUTPUT_NAME: ModelOutput(quantity="", unit="", sample_kind="system")},
        atomic_types=list(atomic_types),
        interaction_range=float(interaction_range),
        length_unit="angstrom",
        supported_devices=["cuda", "cpu"],
        dtype="float64",
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    AtomisticModel(wrapper, ModelMetadata(name=name, description=description),
                   capabilities).save(str(out_path))
    return out_path
