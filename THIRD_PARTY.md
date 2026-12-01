# Third-party material in this repository

This repository is licensed under the GNU General Public License, version 3 or (at your
option) any later version, `GPL-3.0-or-later`, for its code and its released files: the
text is `LICENSE`, the notice is in `docs/licensing.md`. The data, the figures drawn here
and the documents made by this project are licensed under CC BY 4.0
(`LICENSES/CC-BY-4.0.txt`); `docs/licensing.md` gives the scope of each grant. Neither
grant covers the third-party material of the table below, which keeps its upstream's
terms.

Not licensed here at all: `figures/reference/`, the manuscript's own figure files, copied
for comparison; they are not licensed for reuse from this repository.
`figures/readme/framework.png`, a rendering of the manuscript's Fig. 1
(`figures/reference/Fig1.pdf`), has the status of that file. The two schematics
`figures/fig4_agi_es/figdata/schematic.pdf` and
`figures/ed2_agi_es_latent/figdata/schematic.pdf` are the manuscript's own schematics:
their status is the manuscript's, and no grant is made for them here, nor for panel a of
the drawn Fig. 4 and Extended Data Fig. 2, which places them.

Code and data in this tree that others wrote or made, as found on 2026-11-17 by reading
each file's header and each upstream's licence (the column "its licence, as upstream
states it" says where each was read). Each row says what it is, where it is here, where
it comes from, the licence its upstream states and how it is used. This file
states facts only; where a question is open, it says "not determined".

How each row relates to the repository's licence:

* BAMBOO: `src/entrovamp/models/encoder.py` is adapted from BAMBOO, whose file states GPL
  version 2 "or (at your option) any later version" (its header at `release_202404`);
  this repository uses version 3 under that clause. BAMBOO's copyright line and licence
  notice are reproduced verbatim in the file's header, which also lists the local changes.
* TorchMD-NET: whether any TorchMD-NET text reached `encoder.py` through BAMBOO: not
  determined; no MIT notice is reproduced.
* the PLUMED patch: it modifies an LGPL-3.0-or-later file (`metatomic.cpp`'s header at
  `v2.10.0`) and is labelled LGPL-3.0-or-later in its header.
* the compiled code in the released CV files: each of the three TorchScript archives
  under `data/released/` (`cv_agi_mh1_{alpha,cubic,hcp}.pt`) holds, besides
  this repository's encoder and CV, metatomic-torch's model wrapper and PyTorch's own
  modules, compiled by TorchScript and unmodified; both are BSD 3-Clause, whose notices
  are reproduced in full at the end of this file, as the licence asks of a redistribution
  in binary form.
* the alanine dipeptide arrays: the origin of their MD is not recorded, so their terms are
  not known and the project's CC BY 4.0 grant is not made for them.
* the three raster crystal images embedded in `figures/fig4_agi_es/figdata/schematic.pdf`
  and `figures/ed2_agi_es_latent/figdata/schematic.pdf`: origin not recorded, so their
  terms are not known and no grant is made for them. The terms of the font subsets these
  PDFs embed (Arial, Latin Modern Math) are not recorded; no grant is made for them.

| item | location here | upstream | licence | use |
| --- | --- | --- | --- | --- |
| the GET encoder's layers (`GaussianSmearing`, `GETAttnFirst`, `GETAttn`, `GETEncoder`) | `src/entrovamp/models/encoder.py` | ByteDance BAMBOO, `models/bamboo_get.py` (`LinearAttnFirst`, `LinearAttn`), branch `release_202404`, <https://github.com/bytedance/bamboo>; reached through the authors' research code | GNU General Public License, version 2 or (at your option) any later version; Copyright 2022-2024 Bytedance Ltd. and/or its affiliates (the file's header upstream; the repository's `LICENSE` is the GPL v2 text) | adapted: the same structure, variable names and update equations, renamed; the file's header states the source, reproduces BAMBOO's copyright and licence notice verbatim and lists the local changes |
| what BAMBOO's GET took from the TorchMD-NET Equivariant Transformer (Thölke and De Fabritiis 2022) | `src/entrovamp/models/encoder.py`, through BAMBOO | TorchMD-NET, <https://github.com/torchmd/torchmd-net> | MIT; Copyright (c) 2021-2023 Universitat Pompeu Fabra (its `LICENSE`) | not determined whether any of its text reached this file through BAMBOO; the paper is cited in the file |
| a patch of PLUMED's metatomic action (releases the GIL around one autograd call) | `env/plumed_metatomic_gil.patch`, applied by `env/build_plumed.sh` | PLUMED 2.10.0, `src/metatomic/metatomic.cpp`, <https://github.com/plumed/plumed2> | GNU Lesser General Public License, version 3 or (at your option) any later version; Copyright (c) 2024 The METATOMIC-PLUMED team (the file's header at `v2.10.0`) | vendored patch: a modification of that file (a few context lines and a new class); its header carries the label |
| metatomic-torch's model wrapper (`AtomisticModel`, with `_quantities`), compiled into each archive by `export_metatomic` | the three released CV files, `data/released/checkpoints/enhanced_sampling/cv/agi380/cv_agi_mh1_{alpha,cubic,hcp}.pt`: their members `code/__torch__/metatomic/torch/` | metatomic-torch 0.1.17, <https://github.com/metatensor/metatomic> | BSD 3-Clause License; Copyright (c) 2025, metatomic developers (the installed wheel's `metatomic_torch-0.1.17.dist-info/licenses/LICENSE`, read 2026-11-18; its metadata: `License-Expression: BSD-3-Clause`) | compiled by TorchScript when the CV was exported, unmodified; the notice is reproduced below |
| PyTorch's modules the CV calls (`torch.nn` modules, `torch.nn.functional`, `torch.autograd.profiler`), compiled into each archive | the same three files: their members `code/__torch__/torch/` | PyTorch 2.6.0, <https://github.com/pytorch/pytorch> | BSD-style, the 3-clause terms with the copyright lines "From PyTorch:" (the first: "Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)") (the installed wheel's `torch-2.6.0+cu124.dist-info/LICENSE`, its first section, read 2026-11-18; its metadata: `License: BSD-3-Clause`) | compiled by TorchScript, unmodified; the notice is reproduced below |
| the alanine dipeptide arrays and molecule geometry | `figures/si/alanine/figdata/` (`states_k4.npz`, `fes.npz`, `eigenvalues_k8.npz`, `molecule_atoms.npz`, `molecule.png`) | the authors' research code; the MD behind it: **origin not recorded**. The input file names that code records (`alanine-dipeptide-3x250ns-backbone-dihedrals.npz`, `alanine-dipeptide-nowater.pdb`) and the $3 \times 250$ ns size match the public mdshare dataset of the Computational Molecular Biology group, FU Berlin, by name and size only | not recorded (mdshare's site states CC BY 4.0 "unless stated otherwise" for its data; that these arrays come from it is not established) | data: reduced from that code's output (narrowed to int8 / float32; the free-energy surface computed), `figures/si/alanine/figdata/provenance.md` |

Not in the tree, named for completeness: LAMMPS, PLUMED and the Python packages the
recipes install, which are downloaded and built on the user's machine, not distributed
here (`env/`, `docs/env_es.md`). Among them, cuequivariance-ops-torch-cu12 0.9.1
(`env/setup_mliap_env.sh` installs it), whose PyPI metadata states "Other/Proprietary
License (NVIDIA Proprietary Software)". Also not in the tree, nor any export of it: the
MACE-MH-1 foundation model, which the user fetches from its release (`env/build_lammps.sh`
names the URL and the checksum) and whose release's notes state the ASL licence
(`docs/env_es.md`); the ASL's text makes the code available "only for academic
non-commercial use" (<https://github.com/gabor1/ASL>, `ASL.md`).

The MD output computed with MACE-MH-1 (`data/tiny/`; the start configuration under
`data/released/`, `final2.data`): this project's
own simulation output, offered under the grant that covers its folder so far as this
project holds rights in it; whether the ASL bears on the output of a simulation run with
the potential is not determined.

## Notices of the code compiled into the released CV files

As the BSD 3-Clause License asks of a redistribution in binary form, the notices of the
two libraries whose code the three released CV files carry, compiled (rows above), are
reproduced here verbatim from the installed wheels.

### metatomic-torch 0.1.17 (`metatomic_torch-0.1.17.dist-info/licenses/LICENSE`)

```text
BSD 3-Clause License

Copyright (c) 2025, metatomic developers

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived from
   this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE
FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL
DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY,
OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

### PyTorch 2.6.0 (`torch-2.6.0+cu124.dist-info/LICENSE`, the section on PyTorch itself)

```text
From PyTorch:

Copyright (c) 2016-     Facebook, Inc            (Adam Paszke)
Copyright (c) 2014-     Facebook, Inc            (Soumith Chintala)
Copyright (c) 2011-2014 Idiap Research Institute (Ronan Collobert)
Copyright (c) 2012-2014 Deepmind Technologies    (Koray Kavukcuoglu)
Copyright (c) 2011-2012 NEC Laboratories America (Koray Kavukcuoglu)
Copyright (c) 2011-2013 NYU                      (Clement Farabet)
Copyright (c) 2006-2010 NEC Laboratories America (Ronan Collobert, Leon Bottou, Iain Melvin, Jason Weston)
Copyright (c) 2006      Idiap Research Institute (Samy Bengio)
Copyright (c) 2001-2004 Idiap Research Institute (Ronan Collobert, Samy Bengio, Johnny Mariethoz)

From Caffe2:

Copyright (c) 2016-present, Facebook Inc. All rights reserved.

All contributions by Facebook:
Copyright (c) 2016 Facebook Inc.

All contributions by Google:
Copyright (c) 2015 Google Inc.
All rights reserved.

All contributions by Yangqing Jia:
Copyright (c) 2015 Yangqing Jia
All rights reserved.

All contributions by Kakao Brain:
Copyright 2019-2020 Kakao Brain

All contributions by Cruise LLC:
Copyright (c) 2022 Cruise LLC.
All rights reserved.

All contributions by Arm:
Copyright (c) 2021, 2023-2024 Arm Limited and/or its affiliates

All contributions from Caffe:
Copyright(c) 2013, 2014, 2015, the respective contributors
All rights reserved.

All other contributions:
Copyright(c) 2015, 2016 the respective contributors
All rights reserved.

Caffe2 uses a copyright model similar to Caffe: each contributor holds
copyright over their contributions to Caffe2. The project versioning records
all such contribution and copyright details. If a contributor wants to further
mark their specific copyright on a particular contribution, they should
indicate their copyright solely in the commit message of the change when it is
committed.

All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in the
   documentation and/or other materials provided with the distribution.

3. Neither the names of Facebook, Deepmind Technologies, NYU, NEC Laboratories America
   and IDIAP Research Institute nor the names of its contributors may be
   used to endorse or promote products derived from this software without
   specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE
LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
POSSIBILITY OF SUCH DAMAGE.
```
