# CL112 · How much does earlier movement teach about a new stroke?

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/motion_memory.py) · [Recount](../../scripts/continual/motion_memory_score.py) · [Predictions](results.json)

**The first 142 practice strokes cut the mean 100 ms error on follow-up shots from 33.7 to 15.7 mm.** A nearest-example predictor did better there. The local fit qualified for a test of changed commands. The continued updates missed their gate. No game action changed.

A stroke supplies every observed six-control transition from tick one through the measurement, including overlapping windows and unsuccessful strokes. The 142 earlier TT2052 strokes on the CL026 stand supplied 1,470 such examples. Estimate the joint displacement from two encoder samples, the public reference and intended commands. Learn a local linear correction to a constant tracking speed limit, independently per joint. Query from readings rounded to 4096 steps per revolution. For scoring, compare the resulting blade position with the one obtained by the same TT1065 optical map from the actual encoders. This comparison measures joint prediction through a learned map. It cannot detect a systematic error shared by both copies of the map.

Mean center error in mm on follow-up shots. Each column starts from an independent copy of the same practice memory.

| Learner | CL111 stock games | Rapid 115 g | Rapid 85 g | Rapid 160 g |
|---|---:|---:|---:|---:|
| Carry | 15.66 | 14.76 | 12.75 | 20.76 |
| Frozen | 16.49 | 15.39 | 13.08 | 23.26 |
| Cold at switch | 33.73 | 26.82 | 24.91 | 28.70 |
| Wins only | 18.68 | 16.59 | 13.69 | 23.79 |
| Faults only | 21.21 | 18.15 | 16.29 | 24.02 |
| Global regression | 17.39 | 17.65 | 17.20 | 19.86 |
| Nearest | 11.16 | 15.56 | 14.10 | 18.79 |
| Fixed speed | 93.83 | 85.97 | 79.34 | 96.89 |
| Follow reference | 179.47 | 159.51 | 150.22 | 174.02 |

The full game sequence includes 16 opening shots for learning and 22 follow-ups for the comparison. Each rapid column uses the same 61 approaches, of which 60 had a reading at the chosen endpoint. No observed endpoint came after or at impact. Earlier practice launches were disjoint. Filtering outcomes restricts the size of practice as well as its content. The 160 g test alone met the gain over frozen and restricted learners, and two simpler predictors beat it there. On the first 20 practice probes the carry error started at 13.83 mm and ended between 13.47 and 15.05 mm. The load changes in [CL045](../cl045_payload/README.md) begin at onset. Recovery under that load remains untested here.

Scoring took 2.74 CPU seconds after imports. Run from the repository root with single-threaded BLAS. The CPU field varies.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.motion_memory_score
.venv/bin/python -m pytest -q tests/test_motion_memory.py
```
