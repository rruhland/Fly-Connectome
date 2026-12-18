# CL471 · Reusing a camera correction on the next drop

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/wrist_drift.py) · [Grader](../../scripts/continual/wrist_drift_score.py) · [Data](results.json) · [Tests](../../tests/test_wrist_drift.py)

Use the apparent size of a 40 mm sphere in the outside view to predict its bearing from the moving wrist. Each valid bracket estimates a local angular correction by linear least squares. Ignore estimates beyond 8°. Apply the coordinate median of the last five estimates on subsequent observations. Correct the two wrist rays before interpolation. When triangulation fails, fall back to outside range. Learn even on rejected stereo positions. The camera pose supplied to the learner has the injected error. It never sees the applied rotation, grading reference, recording name or change label.

Replay [CL466](../cl466_staggered_preflight/README.md) in center, changed, repeated changed, repeated center order. The wrist registration error stays fixed at first, reverses at the third recording and returns at the fourth. Mirror and repeat with zero slip. Same two simulated trajectories in all conditions. Use every available outside measurement, including fallbacks. Grade Euclidean center error in mm. Each cell is median / p95.

| Estimate | First sign | Opposite sign | Correct registration |
|---|---|---|---|
| Fixed registration | 5.55 / 8.93 | 4.83 / 9.15 | 1.55 / 5.32 |
| Rolling | 3.64 / 8.94 | 3.62 / 8.13 | 3.65 / 8.87 |
| Restart each drop | 3.66 / 8.12 | 3.64 / 8.13 | 3.65 / 9.19 |
| All history | 3.78 / 17.04 | 3.48 / 12.56 | 2.75 / 5.92 |
| Outside only | 3.59 / 9.35 | 3.59 / 9.35 | 3.59 / 9.35 |

On the first bracket of the second drop, reuse reduced 6.81 and 7.70 mm to 2.26 and 2.31. After the reversal, rolling medians were 3.18 and 3.15 vs 13.23 and 9.03 with unlimited history. But the same rule degraded a correct setup, including 0.79 to 2.25 on the second drop's first bracket. One shifted p95 also narrowly missed. Stop. A learner can transfer a bias as readily as a useful correction. No demonstration that more accurate positions help motion.

Recreate the two CL466 local folders and run `python -m scripts.continual.wrist_drift_score /path/center /path/changed`. The grader verifies complete pixel hashes. Processing p99 for correction alone was 1.51 ms. This excludes RGB extraction and transport. Primary, 4.34 CPU seconds.
