# es/agi: AgI at 380 K, the enhanced sampling

Three unbiased NPT runs at 380 K train the joint CV; 92 metadynamics runs start from the
$\alpha$ run's last configuration. The paper's are the 20 GNN and 32 latent runs biasing
$h_\alpha$ (Fig. 4, Extended Data Figs. 1 and 2, Tables S6 and S7).

Table S2 lists the unbiased runs; the path-CV runs are not in the paper. Analysis:
`experiments/es_agi/`. Records: `docs/md.md`, "AgI 380 K enhanced sampling".

## Runs

| runs | file (under `results/es/`) | frames |
| --- | --- | --- |
| `<phase>_380K_npt`: alpha, cubic, hcp | `unbiased/agi380_<phase>_s1/traj_full.lammpstrj` | 110001 / 10 fs |
| `gnn_<family>_s<N>` (20+20+4) | `gnn/es380_agi_<family>_s<N>/traj.lammpstrj` | 10001 / 100 fs |
| `latent_<family>_s<N>` (32+8+8) | `latent/esml380mlp64_agi_<family>_s<N>/traj.lammpstrj` | 10001 / 100 fs |

`results/manifest.yaml` (contract 2) lists the 95 runs. Companions: `alpha_380K_npt`
carries `start_data` (`final2.data`); every biased run its `colvar`, `hills`, `deck` and
`log`, a GNN run also the two `cv_models` it loads.

## Files

| file | contents |
| --- | --- |
| `code/unbiased/` | the unbiased runs' decks, job scripts, dump joiner and starting cells |
| `code/biased/es_agi.in`, `es_agi_bundle.pbs` | the GNN-CV runs' input and launcher (transcribed) |
| `code/biased/env_notes.md` | the launcher's queue lines, the engine and its environment |

## Usage

Unbiased runs (engine and potential: `docs/env_es.md`; not run as written here). Biased runs:
`experiments/es_agi/run/07_md.sh`. Mapping the paper's runs where they exist: `docs/md.md`.

```sh
# ENV_SETUP sources env_lmp.sh, exports MH1LMP, MH1_RUNS (empty), MH1_POTENTIAL_MATPES_R2SCAN
# REPO holds stage1_mace_es/runs/ with the two .in files; CELLS=<abs path>/code/unbiased/cells
# edit #PBS -q, -P; submit pbs_mh1_agi_ctrl390.pbs with TK=380, ARMS="alpha_s1 cubic_s1 hcp_s1",
#   NSTEPS=500000, ENV_SETUP, REPO, CELLS; then pbs_mh1_agi_ctrl390_cont.pbs, NSTEPS=600000
python code/unbiased/concat_lammps_dumps.py $MH1_RUNS/agi380_<phase>_s1   # per run
python md/link_results.py es/agi && python md/manifest.py --check es/agi
```

## Protocol

- Engine: LAMMPS 10 Dec 2025 (Development), Kokkos 5.0.0, one GPU, double precision. [logs]
- Potential: MACE-MH-1 `matpes_r2scan`, ML-IAP cuEquivariance fp32, sha256 `cc0d7f58…`. [logs; file]
- Latent biased runs: `mles_ml380mlp64.pt`, sha256 `7def9c77…`. [provenance.txt]
- NPT at 380 K and 1 bar, time step 1 fs; type 1 = Ag, 2 = I. [decks]
- Unbiased: ideal 0 K cells, seeds 79001 / 79101 / 79201, 1.1 ns, dump every 10 fs. [decks]
- Training cut 250 ps, 85001 frames used per run. [run record]
- Biased: from `final2.data`, seed 95000 + N, 10 ps unbiased, then 1 ns. [decks; logs]
- Not recorded: the first unbiased job's command lines; how the step-500000 state reached
  `final.restart`; the GPU model.
