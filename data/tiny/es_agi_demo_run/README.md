# data/tiny/es_agi_demo_run/

`es380_agi_halpha_s2/` is a 145 ps cut of the archived AgI metadynamics run `halpha_s2` (the
`md/` run `es/agi/gnn_halpha_s2`), thinned to one frame per ps, positions only. It shows how
`run/10_analyze_run.sh` and its diagnosis page work; no number from it is a result. Real use
needs MD of your own, of 1 ns or more (the campaign's runs are 1 ns each).

## Usage

From the repository root, either command draws the page; the first runs the second after a
preflight:

```bash
bash experiments/es_agi/run/reproduce.sh --route demo
bash experiments/es_agi/run/10_analyze_run.sh data/tiny/es_agi_demo_run/es380_agi_halpha_s2 \
    --plot experiments/es_agi/_reproduce/diagnosis_halpha_s2.png \
    --checkpoint data/released/checkpoints/enhanced_sampling/training/agi_joint_kag14_mh1_380/best-epoch007-loss-6.8509.ckpt
```

The page is `experiments/es_agi/_reproduce/diagnosis_halpha_s2.png`, in a git-ignored folder
of the experiment; its classifier panel uses the released joint checkpoint. `--route demo`
also writes the record `experiments/es_agi/_reproduce/one_run_es380_agi_halpha_s2.json`
(`--out`), equal to `expected.json`, the tool's record of this folder. No engine, no GPU;
about 30 s.

## Files

The cut holds the first 145 ps of biased time:

- The dump keeps every 10th saved frame (one per ps; the run saved one per 0.1 ps) and
  positions only, without the velocity columns.
- The COLVAR, the HILLS and the production thermo rows of `lmp.log` stop at the same time;
  the run's PLUMED deck is included as it is.
- So the five stacking frames are read at 95, 106, 118, 129 and 140 ps, up to 0.5 ps from
  the full run's 95, 106.2, 117.5, 128.8 and 140 ps.

The verdict equals the full run's census (`experiments/es_agi/expected/agi_es380.json`):
first conversion at 90 ps, bias at conversion $80.5\,k_BT$, stacking unit c (3C) in 5 of 5
frames, product $\gamma$.
