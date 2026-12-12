# TT1360 · Can a faster upward stroke and a flatter face work together?

**Keep the original stroke.** The combined correction saved no misses and spoiled two wins. The direction of the change was often right. The arm achieved little of the requested upward speed on most shots.

| Historical shots | Active | Original | Combined | Reversed | Angle only | Speed only | Half target |
|---|---:|---:|---:|---:|---:|---:|---:|
| TT1189, TT1251 and TT1187, 35 shots | 21 | 17 | 15 | 17 | 14 | 16 | 16 |
| TT1255, 9 shots | 4 | 7 | 7 | 5 | 6 | 7 | 7 |
| TT1303, 11 shots | 10 | 0 | 0 | 1 | 1 | 0 | 0 |

Counts are legal returns, including untouched cases. The combined change lost two of five active development wins on launches 6381 and 5717. It preserved both active TT1255 wins. TT1303 supplies failure examples only. The three groups use disjoint launch IDs. The [TT1280](../tt1280_speed_practice/README.md) development shots include a repeated public history, inactive here. TT1255 contributed to the exploratory [TT1311](../tt1311_forward_gap/README.md) diagnosis. All outcomes were already available.

At control eight, read the current camera estimate and joint angles. Require initial incoming y velocity below −4.25 m/s, current y velocity at most −3.6 m/s, height below 0.97 m and y between −1.45 and zero. A curved receiving plane gives a time index. A single damped linear inverse maps the requested change in the face normal's upward component (−0.08) and blade speed (+0.50 m/s upward) to eight direct joint drive corrections. It uses the earlier TT653 feedback response and current TT1065 encoder tangent. The largest drive correction is limited to 0.55. Half targets pass through the same limit independently. Only one target is needed per trial.

In the last complete encoder interval before the earliest of three contacts, the combined change flattened the face and raised upward speed relative to the reversed change on **27/32** shots. Relative to the original, both improved on **20/32**. Development median upward speed increased by just 0.010 m/s. Median forward separation speed rose by 0.262 m/s. [TT1361](../tt1361_lift_audit/README.md) traces the discrepancy.

[TT1106](../tt1106_causal_preparation/README.md) refreshed the body-dependent finish using the changed encoder and reference trajectory. Optical readings came from the original movement throughout. Only the isolated evaluator used simulator snapshots, contacts or scores. All baseline movement commands, awards and separation velocities were checked. The result missed the gate for live evaluation. No deployment or complete-game result.

[Protocol](protocol.json) · [Trials](summary.json) · [Runner](../../scripts/experimental/tt1360_coupled_lift.py) · [Checks](../../tests/test_tt1360_coupled_lift.py)

Run with the existing protocol and CPU core 2 available. Repeating TT1360 replaces timing metadata. Rerun both checks afterward to refresh their source hashes.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1360_coupled_lift run 2
.venv/bin/python -m scripts.experimental.tt1361_lift_audit 2
.venv/bin/python -m scripts.experimental.tt1362_lift_prediction 2
.venv/bin/python -m pytest -q tests/test_tt1360_coupled_lift.py
```
