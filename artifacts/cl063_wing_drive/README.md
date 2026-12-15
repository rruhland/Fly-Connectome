# CL063 · Distilling a high lateral movement

[Plan](PROTOCOL.md) · [Training and reissues](../../scripts/continual/wing_drive.py) · [Scoring](../../scripts/continual/wing_score.py) · [Cases](results.json) · [Tests](../../tests/test_wing_drive.py)

An independent review noticed a coordinated outward pan, opposing roll and extended elbow in earlier teacher successes. The review also identified an exploratory region in the public optical forecast, more than .18 m off center and above 1.18 m at the receive plane. This region was chosen after examining historical performance. These are development results.

Use one representative per successful teacher input from CL034 and CL035, 71 in all. Choose the stable movement minimizing summed distances to other stable movements on the same input. Include each of five joint positions scaled by .25 rad, each rate by .015 rad per control, and timing relative to the optical forecast by two controls. Leave out all movements from the current launch. Fit a local affine relation in mirrored optical coordinates to the pose, rates and timing residual. Commands use only the earlier fit, the public onset and current references. Use TT2051 for the other shots.

| Movement | Rapid 12 | Other 4 | Continuous stand prefixes 5 |
|---|---:|---:|---:|
| TT2051 | 0 / 0 | 3 / 3 | 0 / 0 |
| Local affine | 6 / 2 | 2 / 2 | 2 / 2 |
| Closest complete drive | 8 / 6 | 0 / 0 | 1 / 1 |
| Weighted average | 2 / 1 | 0 / 0 | 0 / 0 |
| Shuffled affine | 1 / 0 | 0 / 0 | 0 / 0 |

Legal / stable with nominal and both 1 mm changes. Counts cover the triggered part of 61, 142 and 21 historical arrivals, respectively. The first two use transferred arm states from the earlier clamp. The last uses true stand states from CL048 and overlaps some rapid launch IDs. No policy receives the future trajectory. All original outcomes checked.

**The primary fit missed the rapid criterion.** It got ten forward departures compared with zero originally, but only two stable returns vs three required. Stop fitting this local regression. The closest complete motion was a secondary control. Its six extra stable rapid returns would raise historical stand coverage from 35 to 41 of 61. It displaced all three other stable triggered returns. The [continuous check](../cl064_live_wing/PROTOCOL.md) tests whether that risk is worthwhile on a different sequence with one fixed library. Neither calculation establishes online learning.

Cost 155 native trials in 15.17 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native repetition rewrites timing metadata
# .venv/bin/python -m scripts.continual.wing_drive
.venv/bin/python -m scripts.continual.wing_score
.venv/bin/python -m pytest -q tests/test_wing_drive.py
```
