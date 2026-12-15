# CL203 · Predicting joint movement by learning one control interval at a time

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/motion_steps.py) · [Evaluation](../../scripts/continual/motion_steps_score.py) · [Record](results.json)

At 60 Hz, accumulate the products of a small feature vector with itself and the next measured encoder change. Solve a regularized linear system for five outputs when a forecast is needed. Features include motion, commands, tracking error, several smooth approximations of saturation and how tracking depends on the current configuration. After observing tick six, feed each prediction back as the next starting angle using the issued references only. Both reference history and measured initial angles agree with the historical recordings. Optical blade position comes from the existing learned forward kinematics for both measured and predicted angles.

| Practice | A error in mm after eight controls | B error in mm after eight controls |
|---|---:|---:|
| Capped pursuit | 57.4 / 116.5 | 40.5 / 124.9 |
| Linear, 103 stock | 77.3 / 198.1 | 75.6 / 188.1 |
| One stock | 60.0 / 152.5 | 60.2 / 150.8 |
| Eight stock | 31.3 / 154.7 | 30.1 / 136.9 |
| Stock wins only | 34.3 / 166.3 | 38.9 / 161.2 |
| Stock faults only | 21.7 / 73.7 | 16.9 / 64.0 |
| All 103 stock | 26.0 / 109.6 | 20.8 / 85.6 |
| All 1,236 movements | 3.7 / 14.4 | 4.7 / 18.9 |

Each cell is median / 90th percentile over the other 11 motion labels on the 23 and 29 separate arrivals. That gives 253 and 318 available observations with one missing on B. The mixed rule can repeat a familiar action. One-step errors on these actions after stock practice were just 1.43 mm on both groups. The eight-step forecast missed the 20 mm criterion. Mean absolute shoulder angle errors reached .078 and .064 rad. On stock itself the median center errors were 3.7 and 4.7 mm. **Stop extrapolation from stock alone.**

The full battery provided 32,211 transitions vs 2,899 from stock. The wins-only and faults-only groups contributed 1,240 and 1,659. More samples and more varied motion are confounded. [CL204](../cl204_diverse_practice/README.md) tests the effect of varying practice with the same number of movements. These tests measure agreement with encoder-derived positions under simulated dynamics. They do not measure the error of the optical kinematic calibration.

Recount with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.motion_steps_score`. CPU .40 seconds after archive checks.
