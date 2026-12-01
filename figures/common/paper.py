"""The manuscript's figures and tables in the paper's order, and the directory of ``figures/`` that draws each.

``ARTIFACTS`` gives each one's directory, relative to ``figures/``, or the reason it is not drawn here;
``EARLIER`` the directories under ``earlier/`` that draw an earlier version of a current figure. The numbers
are the manuscript's at ``MANUSCRIPT_READ``; the LaTeX label identifies an artifact. ``paper_file`` is the
figure's file in the manuscript's ``figures/`` at ``REFERENCE_READ``, copied to ``figures/reference/``.
"""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path

FIGURES = Path(__file__).resolve().parents[1]
OUT = FIGURES / "out"
REFERENCE = FIGURES / "reference"

#: Folders of figures/ whose subfolders are artifact directories.
GROUPS = ("si", "earlier")

#: The manuscript commit whose numbering ARTIFACTS carries, and the date it was read.
MANUSCRIPT_READ = ("2233421", "2026-11-30")

#: The manuscript commit whose figures/ folder figures/reference/ copies byte for byte.
REFERENCE_READ = ("2233421", "2026-11-30")


@dataclass(frozen=True)
class Artifact:
    """One figure or table of the manuscript."""
    name: str                 # "Fig. 2", "Extended Data Fig. 1", "Fig. S5", "Table S9"
    label: str                # the LaTeX label
    paper_file: str           # under the manuscript's figures/, or the .tex it is set in
    directory: str | None     # figures/<directory>/, or None: not drawn here
    why_not: str = ""         # the reason when directory is None
    note: str = ""            # what the drawing here is, when it is not exactly the paper's
    earlier: str | None = None  # figures/<earlier>/ draws an earlier version of it
    title: str = ""           # what it shows, from its caption's first words (<= 45 characters)

    @property
    def is_figure(self) -> bool:
        """A figure has a file of its own; a table is set in a .tex."""
        return not self.paper_file.endswith(".tex")

    @property
    def reference(self) -> Path | None:
        """``figures/reference/<paper_file>`` for a figure, None for a table."""
        return REFERENCE / self.paper_file if self.is_figure else None


@dataclass(frozen=True)
class Earlier:
    """A directory that draws an earlier version of a current figure."""
    directory: str            # figures/<directory>/, whose draw.py names EARLIER_VERSION_OF
    of: str                   # the current artifact's name, as in ARTIFACTS
    differs: str              # one sentence: what differs from the paper's figure


SCHEMATIC = "a schematic, not drawn from data: reference only"
TEXT_TABLE = "a table of settings typed in the manuscript, with no number this repository computes"

ARTIFACTS: list[Artifact] = [
    Artifact("Fig. 1", "fig:pipeline", "Fig1.pdf", None,
             "hand-drawn in Figma; " + SCHEMATIC,
             title="Entropy by timescale; the framework"),
    Artifact("Fig. 2", "fig:toy_agi", "Fig2_toy_AgI.pdf", "fig2_toy_agi",
             title="Three-well potential states; AgI entropy"),
    Artifact("Fig. 3", "fig:lps_stability", "Fig3_LPS.pdf", "fig3_lps",
             title="Li3PS4 entropy and phase stability"),
    Artifact("Fig. 4", "fig:agi_es", "Fig4_AgI.pdf", "fig4_agi_es",
             note="panel a is the manuscript's own schematic, committed as the vector file "
                  "the published page includes; panels b and c are drawn here",
             title="AgI enhanced sampling at 380 K"),
    Artifact("Fig. 5", "fig:workflow", "Fig5_workflow.pdf", None, SCHEMATIC,
             title="Workflow for the entropy at a temperature"),
    Artifact("Extended Data Fig. 1", "edfig:agi_sd_gallery_gnn",
             "EDFig1_AgI_sd_gallery_GNN.pdf", "ed1_sd_gallery",
             note="the eight panels are drawn as discs from the committed screen "
                  "coordinates in place of the rendered panels the published page places",
             title="Stacking-disordered AgI sequences"),
    Artifact("Extended Data Fig. 2", "edfig:agi_es_latent", "EDFig2_AgI_ES_latent.pdf",
             "ed2_agi_es_latent",
             note="Fig. 4's page on the latent runs; panel a is the manuscript's own schematic "
                  "for this figure (its module box reads \"EntroVAMP (MACE latent)\"), "
                  "committed as the vector file the published page includes",
             title="AgI enhanced sampling, MACE-MH-1 encoder"),
    Artifact("Table S1", "tab:notation", "Supplemental_Material.tex", None,
             "a table of notation",
             title="Notation"),
    Artifact("Table S2", "tab:md", "Supplemental_Material.tex", None, TEXT_TABLE,
             title="Unbiased MD simulations"),
    Artifact("Fig. S1", "fig:Ag_msd", "SI/SI_AgI_msd_NVT.pdf", "si/agi_msd",
             title="AgI mean squared displacement"),
    Artifact("Table S3", "tab:si_lps_dft", "Supplemental_Material.tex", None,
             "DFT and fine-tuned-potential energies of relaxed Li3PS4 structures, "
             "computed outside this repository",
             title="Li3PS4 relaxed-structure energies"),
    Artifact("Fig. S2", "fig:si_lps_potential", "SI/SI_LPS_potential.pdf",
             "si/lps_potential",
             title="Li3PS4, potential vs DFT"),
    Artifact("Fig. S3", "fig:si_lps_md", "SI/SI_LPS_md.pdf", "si/lps_md",
             title="Li3PS4, MD runs"),
    Artifact("Table S4", "tab:windows", "Supplemental_Material.tex", None, TEXT_TABLE,
             title="Frames used at each step"),
    Artifact("Table S5", "tab:frames", "Supplemental_Material.tex", None,
             "the numbers of states and the estimator of each analysis; its Li3PS4 K are "
             "Fig. S6's (si/lps_nstates/figdata, held to this table by "
             "tests/figures/test_figure_si_lps_kselect.py) and its AgI K are "
             "experiments/entropy_agi/expected/agi_entropy.json's; the table is not "
             "rendered",
             title="States and estimators of each analysis"),
    Artifact("Fig. S4", "fig:alanine", "SI/SI_alanine_dipeptide.pdf", "si/alanine",
             title="Alanine dipeptide states"),
    Artifact("Fig. S5", "fig:agi_ksel", "SI/SI_AgI_K_selection.pdf", "si/agi_ksel",
             title="Number of states, AgI"),
    Artifact("Fig. S6", "fig:si_lps_nstates", "SI/SI_LPS_nstates.pdf", "si/lps_nstates",
             title="Number of states, Li3PS4"),
    Artifact("Fig. S7", "fig:si_lps_lagscan_gamma", "SI/SI_LPS_lagscan_gamma.pdf",
             "si/lps_lagscan_gamma",
             title="Lag scan of $\\gamma$-Li3PS4"),
    Artifact("Fig. S8", "fig:si_lps_lagscan_beta", "SI/SI_LPS_lagscan_beta.pdf",
             "si/lps_lagscan_beta",
             title="Lag scan of $\\beta$-Li3PS4"),
    Artifact("Fig. S9", "fig:si_lps_lagscan_alpha", "SI/SI_LPS_lagscan_alpha.pdf",
             "si/lps_lagscan_alpha",
             title="Lag scan of $\\alpha$-Li3PS4"),
    Artifact("Table S6", "tab:es", "Supplemental_Material.tex", "si/tab_es",
             title="AgI enhanced sampling, settings"),
    Artifact("Table S7", "tab:es_products", "Supplemental_Material.tex", "si/tab_es_products",
             title="AgI enhanced sampling, products"),
    Artifact("Fig. S10", "fig:agi_hongliu", "SI/SI_AgI_HongLiu.pdf", "si/agi_hongliu",
             title="Neighbor-count estimator for AgI"),
    Artifact("Table S8", "tab:agi_entropy", "Supplemental_Material.tex",
             "si/tab_agi_entropy",
             title="AgI entropies against experiment"),
    Artifact("Fig. S11", "fig:si_lps_sconfig", "SI/SI_LPS_sconfig.pdf", "si/lps_sconfig",
             title="Li3PS4 configurational entropy"),
    Artifact("Fig. S12", "fig:si_lps_mscan", "SI/SI_LPS_mscan.pdf", "si/lps_mscan",
             title="Li local entropy against neighbors"),
    Artifact("Fig. S13", "fig:si_lps_sitemap", "SI/SI_LPS_sitemap.pdf", "si/lps_sitemap",
             title="Li states and crystal sites"),
    Artifact("Fig. S14", "fig:si_lps_timescales", "SI/SI_LPS_timescales.pdf",
             "si/lps_timescales",
             title="Li state lifetimes and spectra"),
    Artifact("Table S9", "tab:si_lps_ref", "Supplemental_Material.tex", "si/tab_lps_ref",
             title="Li3PS4 reference entropies at 350 K"),
    Artifact("Fig. S15", "fig:si_lps_t0scan", "SI/SI_LPS_t0scan.pdf", "si/lps_t0scan",
             title="Li3PS4 free energies at other $T_0$"),
    Artifact("Fig. S16", "fig:si_lps_directsum", "SI/SI_LPS_directsum.pdf", "si/lps_directsum",
             title="Li3PS4 direct sum against the integral"),
]

EARLIER: list[Earlier] = []


def drawn() -> list[Artifact]:
    """The artifacts drawn here, in the paper's order."""
    return [a for a in ARTIFACTS if a.directory]


def not_drawn() -> list[Artifact]:
    """The artifacts not drawn here, each with its reason."""
    return [a for a in ARTIFACTS if not a.directory]


def earlier() -> list[Earlier]:
    """The earlier versions drawn here, in the paper's order of what they precede."""
    return list(EARLIER)


def figures() -> list[Artifact]:
    """Every artifact that is a figure (main, Extended Data, Supplementary), drawn or not."""
    return [a for a in ARTIFACTS if a.is_figure]


def directories_on_disk() -> list[str]:
    """Every directory of figures/ holding a draw.py, relative to figures/ ("si/alanine")."""
    draws = list(FIGURES.glob("*/draw.py"))
    for group in GROUPS:
        draws += FIGURES.glob(f"{group}/*/draw.py")
    return sorted(p.parent.relative_to(FIGURES).as_posix() for p in draws)


def load(directory: str):
    """Import ``figures/<directory>/draw.py`` as a module, without drawing anything."""
    path = FIGURES / directory / "draw.py"
    spec = importlib.util.spec_from_file_location(
        f"figure_{directory.replace('/', '_')}", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def lps_grid_points() -> list[str]:
    """Li3PS4 grid reports under any ``figures/**/figdata/``, by tag; none, since the grid pins its
    values in ``experiments/entropy_lps/expected/lps_sconfig.json``."""
    return sorted(p.name[len("entropy_"):-len(".json")]
                  for d in directories_on_disk()
                  for p in (FIGURES / d / "figdata").glob("entropy_*_*K.json"))
