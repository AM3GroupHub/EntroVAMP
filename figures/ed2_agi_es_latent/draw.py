"""Extended Data Fig. 2 (edfig:agi_es_latent): Fig. 4's entropy-driven transitions of AgI at 380 K, the CV on the frozen MACE-MH-1 encoder."""
from __future__ import annotations

import importlib.util
import io
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "common"))
import paperstyle as ps  # noqa: E402
import es_blocks as eb  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


def _fig4():
    """Fig. 4's draw.py, the layout this page shares, imported without drawing anything."""
    spec = importlib.util.spec_from_file_location(
        "figure_fig4_agi_es_layout", HERE.parent / "fig4_agi_es" / "draw.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F4 = _fig4()

FIGDATA = HERE / "figdata"
OUT = HERE.parent / "out" / HERE.name
REFERENCE = {"ed2_agi_es_latent.pdf": "EDFig2_AgI_ES_latent.pdf"}

#: The page, in pt: the published PDF's MediaBox, Fig. 4's.
PAGE_PT = F4.PAGE_PT
#: Panel a: this figure's schematic, its top-left corner where Fig. 4's is.
SCHEMATIC = FIGDATA / "schematic.pdf"
#: What draw() says when pypdf, which places the schematic, is not installed.
PYPDF_MISSING = ('ed2_agi_es_latent needs pypdf (>= 3.7) to place its schematic: '
                 'pip install -e ".[figures]"')


def figdata():
    """The committed arrays (``ed2_agi_es_latent.npz``), loaded into memory."""
    with np.load(FIGDATA / "ed2_agi_es_latent.npz") as z:
        return {k: z[k] for k in z.files}


def figure():
    """The page, 510.24 x 297.5 pt, without panel a (``draw`` places the schematic)."""
    ps.use_arial(F4.FS, extra={"xtick.major.size": eb.TICK_LEN,
                               "ytick.major.size": eb.TICK_LEN,
                               "lines.linewidth": 1.0, "axes.titlesize": F4.FS})
    data = F4._Data(figdata())
    fig = plt.figure(figsize=(PAGE_PT[0] / 72, PAGE_PT[1] / 72))
    fig.patch.set_alpha(0.0)
    # a canvas in page millimetres for the boxes, arrows and key (under everything)
    canvas = fig.add_axes([0, 0, 1, 1], zorder=-1)
    canvas.set_xlim(0, F4.W_MM)
    canvas.set_ylim(0, F4.H_MM)
    canvas.set_axis_off()
    canvas.set_gid("canvas")
    F4._panel_b(fig, data)
    F4._panel_c(fig, canvas, data)
    for letter, (x, y) in (("a", (0.0, 2.5)), ("b", (0.0, F4.STRIP_TOP)),
                           ("c", (F4.X_C - 4.5, 2.5))):
        eb.place_text(fig, *F4._xy(x, y), letter, anchor="north west",
                      fontsize=F4.FS_LETTER, fontweight="bold")
    return fig


def _pypdf():
    """pypdf's reader, writer and transformation, or a one-line error naming the extra."""
    try:
        return F4._pypdf()
    except ImportError:
        raise ImportError(PYPDF_MISSING) from None


def _place_schematic(page_pdf: bytes, target: Path) -> None:
    """Put this figure's schematic under the drawn page, its top-left corner at Fig. 4's ``SCHEMATIC_AT``."""
    PdfReader, PdfWriter, Transformation = _pypdf()
    writer = PdfWriter(clone_from=PdfReader(io.BytesIO(page_pdf)))
    schematic = PdfReader(SCHEMATIC).pages[0]
    box = schematic.mediabox
    x_pt = F4.SCHEMATIC_AT[0] / 25.4 * 72 - float(box.left)
    y_pt = (F4.SCHEMATIC_AT[1] + F4.Y0) / 25.4 * 72 - float(box.top)
    writer.pages[0].merge_transformed_page(schematic, Transformation().translate(x_pt, y_pt),
                                           over=False)
    with open(target, "wb") as fh:
        writer.write(fh)


def draw(out: Path | None = None) -> list[Path]:
    """Draw the page into ``out`` (default ``figures/out/ed2_agi_es_latent/``)."""
    _pypdf()                                       # before drawing: fail fast, and say why
    target = (Path(out) if out is not None else OUT) / "ed2_agi_es_latent.pdf"
    target.parent.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with ps.figure_style():
        fig = figure()
        fig.savefig(buf, format="pdf", bbox_inches=None, pad_inches=0.0, dpi=1200,
                    facecolor="none", metadata={"CreationDate": None})   # same bytes each run
        plt.close(fig)
    _place_schematic(buf.getvalue(), target)
    return [target]


if __name__ == "__main__":
    print(*draw(Path(sys.argv[1]) if len(sys.argv) > 1 else None), sep="\n")
