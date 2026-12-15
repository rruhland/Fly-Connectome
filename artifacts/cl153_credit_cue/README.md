# CL153 · Waiting for public credit prevented an early movement

[Plan](PROTOCOL.md) · [Rule and audit](../../scripts/continual/credit_cue.py) · [All observations](results.json) · [Fresh games](../cl152_arc_games/README.md)

In A, player 10012 started preparing on tick 108 while the optical estimate briefly reported incoming movement near the arm. The arm earned credit on tick 145. The opponent contacted the ball at step 168. A single public check, allowing preparation only after the arm has been awarded its return, rejected that early cue. All six correct activations in A and four in B remained, at 11–13 controls of lead. The location check and the combination tied this rule. Prefer the award check in future work. One wrong activation and one missed activation remained in B. The B score and policy were unchanged. There was only one premature movement on the two panels, which was known before registration. This is a retrospective safeguard without demonstrated improvement in wins.

## Consecutive variation on the actual prepared-player deliveries

All 61 earned arrivals are counted. Measure pace, direction from the incoming longitudinal axis, vertical speed and spin at the opponent's first separation, and placement on the near-side bounce. Compare to the preceding delivery within that point, including the opening delivery as the predecessor of the first earned shot. Spin change is the norm of the difference of angular velocity vectors. No physical information is sent to the player. The summary arrays store min, median and max in the order below.

| Quantity | Range A, 29 | Range B, 32 | Median consecutive absolute change A / B |
|---|---|---|---|
| Lateral bounce (m) | −.24 to .46 | −.37 to .39 | .26 / .26 |
| Bounce depth (m) | .54 to 1.24 | .51 to 1.24 | .22 / .23 |
| Departure speed (m/s) | 4.57 to 7.45 | 4.28 to 7.29 | .68 / .88 |
| Horizontal angle (degrees) | −12.1 to 19.4 | −21.1 to 12.2 | 10.3 / 7.3 |
| Vertical speed (m/s) | .03 to 3.13 | −.03 to 3.32 | .72 / 1.41 |
| Spin magnitude (rad/s) | 4.51 to 49.93 | 8.73 to 56.12 | 28.85 / 24.22 vector change |

The older receive-line field was missing on ten and three arrivals. The separation and bounce comparisons covered all. Each delivered shot used request index zero and had a recorded reach certificate. These certificates refer to sampled postures from the original assembly. They cannot guarantee a loaded return from the stand or certify coverage of the full reachable space. The undelivered edge miss remains in the opponent denominator in CL152. Scoring took 3.87 CPU seconds including imports.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.credit_cue
.venv/bin/python -m pytest -q tests/test_arc_games.py
```
