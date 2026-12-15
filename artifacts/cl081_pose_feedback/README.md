# CL081 · Continued updates corrected a weak prior but lost to simple controls

[Protocol](PROTOCOL.md) · [One-pass learner](../../scripts/continual/pose_feedback.py) · [Scoring](../../scripts/continual/pose_feedback_score.py) · [Results](results.json)

**Stop this predictor and selector.** With feedback after each chosen stroke, the arm averaged 14.38 stable returns on 83 later shots. Freezing after the initial practice scored 15. The simple peak joint speed rule scored 16. In archive order the updating arm tied frozen at 14. It beat frozen on six of 24 reordered runs, gaining 1.46 paired wins and displacing 2.08 on average. There is no reliable benefit to the continued update here.

| Control | Stable first 10 | Legal later | Stable later | Stable revisit before → after |
|---|---:|---:|---:|---:|
| Carry | 2.50 | 27.13 | 14.38 | 6.21 → 6.71 |
| Frozen at switch | 2.42 | 27.21 | 15.00 | 6.21 → 6.21 |
| Reset | 2.21 | 26.75 | 14.50 | 6.21 → 5.13 |
| Wins only | 1.67 | 27.25 | 14.33 | 3.33 → 4.50 |
| Failures only | 2.42 | 26.79 | 14.63 | 5.83 → 6.21 |
| Rate limit | 1.96 | 25.00 | 13.00 | 4.00 → 4.00 |
| Peak joint speed | 2.42 | 34.00 | 16.00 | 5.00 → 5.00 |

Entries average 24 permutations of the same launch groups with within-group order preserved. Revisit reuses the 27 earlier inputs without updates. They measure sensitivity and interference, with no independent replication. Stable requires nominal success and both 1 mm changes. Absent candidates count as losses.

**Mechanism.** The earlier CL035 rule estimated absolute joint errors independently. Here a rate limit predicts the initial pose, then one recursive regularized linear fit learns the signed residual of paddle position and face direction from the chosen attempt's encoder reading via TT1065. A unit of normal error weighs .15 m. On the updating arm's exact choices, the average of median prediction errors was 42.67 mm equivalent vs 55.20 frozen and 41.21 for the rate limit alone. The frozen model made the baseline look deceptively weak.

The experiment used existing CL034 and CL035 teacher menus with distinct launch groups. Only angles, rates, timing and body readings entered the selection. Actual encoder observations were read for the chosen movement and single-sign ablations used its award. The tests corrupt unchosen readings and invert alternative outcomes and stress labels. The teacher menus remain privileged practice aids. This replay cost .71 CPU seconds without new physics runs.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.pose_feedback
.venv/bin/python -m scripts.continual.pose_feedback_score
.venv/bin/python -m pytest -q tests/test_pose_feedback.py
```
