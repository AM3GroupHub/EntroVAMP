# Licence

This page holds what each licence of the repository covers, the GNU General Public License
notice, and what neither licence covers. The two grants:

- **GPL-3.0-or-later** (`LICENSE`): the code and the released files. The code is
  `src/`, `scripts/`, the scripts, configs and analysis code of `experiments/`, `env/`,
  the tools of `md/` (its Python scripts, and the LAMMPS decks, job and launch scripts,
  Python scripts and `md/agi/code/.gitattributes` under `md/*/code/` and
  `md/es/*/code/`), `tests/` (its JSON records apart, below), the figures' drawing code
  (`figures/*/draw.py`, `figures/common/`) and the code cells of
  `figures/paper_figures.ipynb`. The released files are the 7 files under
  `data/released/` (`data/README.md`): the joint checkpoint and its training
  config, the latent state head, the three CV files and the AgI start configuration.
- **CC BY 4.0** (Creative Commons Attribution 4.0 International, `LICENSES/CC-BY-4.0.txt`):
  the data, the figures drawn here and the documents made by this project are licensed
  under CC BY 4.0. They are the arrays and records of `figures/*/figdata/` and
  `figures/si/*/figdata/`, every `experiments/*/expected/` record, `data/tiny/`, the JSON
  records of `tests/golden/`, the release manifest `data/released/manifest.json`, the run
  manifests `md/*/results/manifest.yaml` and `md/es/*/results/manifest.yaml`, the starting
  structures under `md/*/code/` and `md/es/*/code/` (`*.data`, `*.lmp`), the run list
  `md/li3ps4/code/runs.csv` and the checksums `md/agi/code/SHA256SUMS`, the Markdown
  documents and the figures the notebook draws (panel a of Fig. 4 and of Extended Data
  Fig. 2, the manuscript's schematics, apart); each with the exceptions below.

## The GNU General Public License notice

SPDX-License-Identifier: `GPL-3.0-or-later`

Copyright (C) 2026 the EntroVAMP authors

This program is free software: you can redistribute it and/or modify it under the
terms of the GNU General Public License as published by the Free Software Foundation,
either version 3 of the License, or (at your option) any later version.

This program is distributed in the hope that it will be useful, but WITHOUT ANY
WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A
PARTICULAR PURPOSE. See the GNU General Public License for more details.

You should have received a copy of the GNU General Public License along with this
program. If not, see <https://www.gnu.org/licenses/>.

The licence text is `LICENSE`.

## Outside both grants

Third-party material in the tree keeps the terms its upstream states, and `THIRD_PARTY.md`
lists each piece with its upstream, its licence and its notice. In short:

* the package's encoder, `src/entrovamp/models/encoder.py`, is adapted from ByteDance
  BAMBOO, whose notice states the GNU General Public License, version 2 or (at your
  option) any later version; this repository uses version 3 under that clause, and
  BAMBOO's copyright line and licence notice are reproduced verbatim in the file's header;
* the PLUMED patch `env/plumed_metatomic_gil.patch` modifies an LGPL-3.0-or-later file and
  is labelled LGPL-3.0-or-later in its header;
* the three released CV files (`cv_agi_mh1_alpha.pt`, `cv_agi_mh1_cubic.pt`,
  `cv_agi_mh1_hcp.pt`) are TorchScript archives that carry, besides this
  repository's encoder and CV, metatomic-torch's model wrapper and PyTorch's modules (BSD
  3-Clause; `THIRD_PARTY.md` reproduces both notices); the other four released files hold
  no code;
* the alanine dipeptide arrays and molecule geometry of `figures/si/alanine/figdata/`, the
  three raster crystal images inside the two schematics below, and the font subsets those
  PDFs embed: their origin or terms are not recorded (`THIRD_PARTY.md`), so no grant is
  made for them.

Not licensed here at all: `figures/reference/`, the manuscript's own figure files, copied
so that a reader sees what each drawing should look like; they are not licensed for reuse
from this repository. `figures/readme/framework.png`, a rendering of the manuscript's
Fig. 1 (`figures/reference/Fig1.pdf`), has the status of that file. The two schematics
`figures/fig4_agi_es/figdata/schematic.pdf` and
`figures/ed2_agi_es_latent/figdata/schematic.pdf` are the manuscript's own schematics,
which Fig. 4 and Extended Data Fig. 2 place under their pages: their status is the
manuscript's, and no grant is made for them here. MACE-MH-1, the potential of the
enhanced-sampling MD, is not in the repository (`THIRD_PARTY.md`, the paragraph after its
table that begins "Not in the tree").

Open questions, stated rather than guessed:

* The MD output computed with MACE-MH-1 (`data/tiny/`; the start configuration
  `final2.data` under `data/released/`): this
  project's own simulation output, offered under the grant that covers its folder so far
  as this project holds rights in it; whether the ASL bears on the output of a simulation
  run with the potential is not determined.
* Whether trained weights are copyrightable: not determined. The released files are
  offered under GPL-3.0-or-later as the code is.
