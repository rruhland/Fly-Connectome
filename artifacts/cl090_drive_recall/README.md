# CL090 · The memory contained good strokes that the online rule failed to select

[Protocol](PROTOCOL.md) · [Motor evaluations](../../scripts/continual/drive_recall.py) · [Update and scoring](../../scripts/continual/drive_recall_score.py) · [Results](results.json)

The 61 CL079 demonstrations came from separate launches. For each incoming forecast over 1.04 m, each memory supplies a depth, joint angles, rates and time offset. The learned optical map predicts the desired blade center and face at that depth. Its stored linear inverse adjusts the joint target. Mirror the stroke if needed and apply the wrist correction already known from the original game. These are direct motor mappings with no future track or simulator query during selection.

| Selection | Contact | Legal | Both endpoints and nominal | All nine | All nine by panel |
|---|---:|---:|---:|---:|---:|
| Original | 12 | 8 | 5 | 5 | 2 + 3 |
| Optical nearest | 14 | 8 | 5 | 5 | 4 + 1 |
| Least joint travel per tick | 6 | 1 | 1 | 1 | 0 + 1 |
| Most wins in practice | 10 | 6 | 4 | 4 | 3 + 1 |
| Frozen or reset | 13 | 8 | 5 | 5 | 4 + 1 |
| Online | 8 | 4 | 3 | 3 | 3 + 0 |
| Cold | 9 | 4 | 2 | 2 | 1 + 1 |
| Update only on wins | 9 | 7 | 4 | 4 | 3 + 1 |
| Update only on faults | 6 | 2 | 2 | 2 | 2 + 0 |
| Any demonstration, hindsight | 17 | 15 | 11 | 11 | 7 + 4 |

**Keep the original as a selectable fallback.** The hindsight union added eight reliable wins, with five on CL087 and three on CL088. Two original reliable wins on CL088 were unavailable from every demonstration. Including the original raises attainable coverage in this limited set to 13/18. The online selector added one and displaced three. Even frozen replaced four nominal wins with four others. No tested replacement passed. [Single-update analysis](../cl091_interference/README.md)

**Training and evaluation.** Practice evaluates all 61 memories on each of 18 earlier higher arrivals from CL048 and CL064. The nearest and original nominal scores matched CL079. Fit ridge regression with penalty four and targets ±.5 for legal and illegal. Each practice arrival has total weight one across 61 attempts. At test, each selected outcome has weight one. Predictors describe optical distance, target movement and rate demand from encoders and references, correction size, predicted blade pose and time. Standardize across the 61 options within each arrival and clip at four standard deviations. The player chooses the highest predicted score. Cold starts with optical nearest. Training observes no stress labels. Reset here means restore the practice predictor before each selection. There is no new feedback usable within a single decision.

Evaluation uses 18 high shots on 14 distinct launches from CL087 and CL088. The two practice panels, demonstration source and evaluation launches are separated. The CL088 order preserves its four interleaved rounds. The prior attachment correction is held fixed per original query, since later arrivals and measurements depend on historical actions. Each online arm observes just its own chosen legal result. Flipping all unselected rewards and perturbation checks leaves all online decisions intact. All nine original outcomes per high input, subject to the CL089 early stopping rule, reproduced. The study is isolated counterfactual replay without new streaks or proof of ability to maintain the next rally.

A worker pool imports the historical modules once, then assigns a separate process to each physical setting. Native assessment used 3,530 trials at 132.77 recorded worker CPU seconds, excluding shared imports and compiler processes. Keep the original artifacts when rescoring. The optional runner skips completed panels.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.drive_recall
.venv/bin/python -m scripts.continual.drive_recall_score
.venv/bin/python -m pytest -q tests/test_drive_recall.py
```
