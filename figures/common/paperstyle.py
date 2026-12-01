"""Drawing style of the paper's figures: every panel saved at its printed size, ``bbox_inches=None``.

Point sizes here are point sizes on the page. ``use_arial()`` is the style of the Arial
figures, in Arial from ``ENTROVAMP_FIGURE_FONTS`` or else DejaVu Sans; ``use_li3ps4()`` is
the Li3PS4 pages'. Draw inside ``figure_style()``.
"""
from __future__ import annotations

import os
from contextlib import contextmanager
import sys
from pathlib import Path

import matplotlib
# Agg unless a backend is already chosen (a notebook's inline backend is left alone)
if "matplotlib.backends" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _mathtext_constants():
    import matplotlib._mathtext as mathtext
    base = mathtext.FontConstantsBase
    return mathtext.SHRINK_FACTOR, base.sup1, base.sub2, base.delta


#: matplotlib's own mathtext constants, as imported.
_MATHTEXT_DEFAULTS = _mathtext_constants()


def _clear_mathtext_cache() -> None:
    """Clear mathtext's layout cache, which is keyed on string, dpi and font, not on the constants."""
    from matplotlib.mathtext import MathTextParser
    cached = getattr(MathTextParser, "_parse_cached", None)
    if hasattr(cached, "cache_clear"):
        cached.cache_clear()


def _set_mathtext(shrink, sup1, sub2, delta) -> None:
    import matplotlib._mathtext as mathtext
    if (shrink, sup1, sub2, delta) == _mathtext_constants():
        return
    mathtext.SHRINK_FACTOR = shrink
    base = mathtext.FontConstantsBase
    base.sup1, base.sub2, base.delta = sup1, sub2, delta
    _clear_mathtext_cache()


@contextmanager
def figure_style():
    """Restore the rcParams and the mathtext constants on exit; save or show the figure inside it."""
    saved = _mathtext_constants()
    _clear_mathtext_cache()
    try:
        with plt.rc_context():
            yield
    finally:
        _set_mathtext(*saved)
        _clear_mathtext_cache()


def reset_mathtext() -> None:
    """Put back matplotlib's own mathtext constants, which ``matplotlib.rcdefaults()`` does not touch."""
    _set_mathtext(*_MATHTEXT_DEFAULTS)


def use_li3ps4(face: str, fs: float, lw_axes: float, lw: float, ink: str, **extra) -> None:
    """The Li3PS4 pages' rcParams in ``face`` on matplotlib's defaults; ``extra`` names have "_" for
    their first dot (``savefig_pad_inches=0.0``). Call inside ``figure_style()``."""
    rc = {
        "font.family": "sans-serif", "font.sans-serif": [face], "mathtext.default": "it",
        "font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs, "ytick.labelsize": fs,
        "legend.fontsize": fs, "text.color": ink, "axes.labelcolor": ink,
        "axes.edgecolor": ink, "xtick.color": ink, "ytick.color": ink,
        "axes.linewidth": lw_axes, "lines.linewidth": lw, "xtick.major.width": lw_axes,
        "ytick.major.width": lw_axes, "xtick.minor.width": lw_axes,
        "ytick.minor.width": lw_axes, "xtick.major.size": 2.6, "ytick.major.size": 2.6,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.direction": "in",
        "ytick.direction": "in", "axes.spines.top": False, "axes.spines.right": False,
        "legend.frameon": False, "savefig.bbox": None, "pdf.fonttype": 42,
        "axes.unicode_minus": True,
    }
    if face == "DejaVu Sans":
        rc["mathtext.fontset"] = "dejavusans"
    else:
        # mathtext.cal only so that the custom set names no missing face; no \mathcal here
        rc.update({"mathtext.fontset": "custom", "mathtext.rm": face,
                   "mathtext.it": f"{face}:italic", "mathtext.bf": f"{face}:bold",
                   "mathtext.cal": face})
    rc.update({k.replace("_", ".", 1): v for k, v in extra.items()})
    matplotlib.rcdefaults()              # no figure inherits another's rcParams
    plt.rcParams.update(rc)
    reset_mathtext()


def open_axes(ax) -> None:
    """Drop the top and right spines and their ticks."""
    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)
    ax.tick_params(top=False, right=False)


def save(fig, target: Path, **kw) -> Path:
    """Write one figure at exactly its ``figsize`` and close it; a PDF gets no ``CreationDate``."""
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.suffix.lower() == ".pdf":
        kw = {**kw, "metadata": {"CreationDate": None, **(kw.get("metadata") or {})}}
    fig.savefig(target, bbox_inches=None, pad_inches=0.0, **kw)
    plt.close(fig)
    return target


#: Ink of text, axes and ticks in the current figures.
INK = "#1A1A1A"
#: Environment variable naming a directory with Arial's TrueType files.
FONT_DIR_VARIABLE = "ENTROVAMP_FIGURE_FONTS"
_ARIAL_FILES = ("arial.ttf", "arialbd.ttf", "ariali.ttf", "arialbi.ttf")


#: How a figure names what to install when a module of the ``figures`` extra is missing.
FIGURES_EXTRA = 'pip install -e ".[figures]" (env/setup_env.sh installs it)'


def figures_extra(module: str, who: str):
    """Import ``module`` of the ``figures`` extra, or raise a one-line ImportError naming ``who``."""
    import importlib
    try:
        return importlib.import_module(module)
    except ImportError:
        raise ImportError(f"{who} needs {module}, which the figures extra installs: "
                          f"{FIGURES_EXTRA}") from None


_SAID: set[tuple[str, str]] = set()


def say_font_fallback(wanted: str, face: str) -> None:
    """One line on stderr, once per process and face, when ``face`` stands in for ``wanted``."""
    if face == wanted or (wanted, face) in _SAID:
        return
    _SAID.add((wanted, face))
    print(f"figures: {wanted} not found, drawing in {face} (same numbers, wider glyphs); "
          f"set {FONT_DIR_VARIABLE} to a folder with arial.ttf, arialbd.ttf, ariali.ttf "
          "and arialbi.ttf (docs/figures.md, Fonts and build)", file=sys.stderr)


def arial_available() -> bool:
    """Register Arial from ``ENTROVAMP_FIGURE_FONTS`` if it names one; say whether it is usable."""
    from matplotlib import font_manager
    folder = os.environ.get(FONT_DIR_VARIABLE)
    if folder:
        for name in _ARIAL_FILES:
            path = Path(folder) / name
            if path.is_file():
                font_manager.fontManager.addfont(str(path))
    try:
        font_manager.findfont("Arial", fallback_to_default=False)
        return True
    except ValueError:
        return False


def use_arial(fs: float, fs_tick: float | None = None, *, legend: float | None = None,
              extra: dict | None = None) -> str:
    """The current figures' rcParams at text size ``fs``, with mathtext sub- and superscripts tightened
    as the research scripts do; returns the face used. Call inside ``figure_style()``.
    """
    face = "Arial" if arial_available() else "DejaVu Sans"
    say_font_fallback("Arial", face)
    fs_tick = fs if fs_tick is None else fs_tick
    rc = {
        "font.family": "sans-serif", "font.sans-serif": [face],
        "mathtext.default": "it",
        "font.size": fs, "axes.labelsize": fs, "xtick.labelsize": fs_tick,
        "ytick.labelsize": fs_tick, "legend.fontsize": fs if legend is None else legend,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": INK,
        "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.minor.width": 0.4,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.minor.size": 1.2,
        "xtick.major.size": 2.0, "ytick.major.size": 2.0, "pdf.fonttype": 42,
        "savefig.bbox": None, "savefig.pad_inches": 0.0,
    }
    if face == "Arial":
        # mathtext.cal only so that the custom set names no missing face; no \mathcal here
        rc.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial",
                   "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold",
                   "mathtext.cal": "Arial"})
    else:
        rc["mathtext.fontset"] = "dejavusans"
    rc.update(extra or {})
    matplotlib.rcdefaults()               # no figure inherits another's rcParams
    plt.rcParams.update(rc)
    _set_mathtext(0.715, 0.5, 0.35, 0.0)
    return face


MM = 1.0 / 25.4
