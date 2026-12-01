# Requirements of `md/es/agi/code/biased/`

`es_agi.in` and `es_agi_bundle.pbs` are the campaign's batch launcher of the 44 GNN-CV biased
runs, transcribed; no step runs them. The experiment's launch step is
`experiments/es_agi/run/07_md.sh` (one run per call, no queue).

- **Queue and accounting.** The source's `#PBS -q` and `#PBS -P` lines (the cluster's queue
  and project) are removed: add your own. The resource lines are the source's.
- **The LAMMPS build and the library environment.** LAMMPS 10 Dec 2025 with Kokkos 5.0.0,
  `mliap unified` with `ghostneigh=no`, `atom_modify map yes` before `read_data`, PLUMED with
  metatomic loaded at runtime and `fix plumed` before `fix npt`, `BUILD_MPI=OFF`, one torch in
  the process (`env/build_lammps.sh`, `docs/env_es.md`), with the MACE-MH-1 head
  `matpes_r2scan` (`pair_coeff * * Ag I`). `ENV_SETUP` is the `env_lmp.sh` that build writes.
  One `lmp` per GPU; four per node in the bundle.
