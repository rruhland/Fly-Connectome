# CL086 · Table observations calibrated a racket for its first simulated drop

[Side-by-side video](transfer.mp4) · [Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/table_drop.py) · [Scoring](../../scripts/continual/table_drop_score.py) · [Results](results.json)

**All four tools stayed in play for six seconds with the measurement carried from table tennis.** Without a measurement, all four lost the ball after one or two flights. In three cases, measurements from table failures alone were sufficient. In the fourth, no fault yielded usable optical evidence and the fallback failed. Win-only and direction-only controls also succeeded on every release.

| Table information | +.08 rad | −.08 rad | +.16 rad | −.16 rad | Still active at 6 s |
|---|---:|---:|---:|---:|---:|
| All available | 17 | 18 | 19 | 17 | 4/4 |
| None | 1 | 2 | 1 | 1 | 0/4 |
| Direction only | 17 | 18 | 19 | 17 | 4/4 |
| Wins only | 17 | 18 | 19 | 17 | 4/4 |
| Faults only | 1 | 18 | 19 | 17 | 3/4 |
| All, bounce parameters frozen | 17 | 18 | 18 | 16 | 4/4 |
| Exact twist for diagnosis | 17 | 18 | 19 | 17 | 4/4 |

Counts are independently replayed consecutive flights. The columns have distinct physics and releases, so pairs within columns are the comparison. The video shows the +.16 rad pair of corrected arms and the zero-memory arm. Both corrected controllers used only wrist images and joint observations during the drop. The fault-only estimate came from four failed table strokes. The upper camera and highlighted ball are for the viewer. The final second holds the result.

**What transferred.** On the stand the uncorrected table player used external vision. For each grip, the median of the available [CL085 measurements](../cl085_table_impulse/README.md) over four complete starts supplied one tool parameter. Visible changes of ball velocity after failed and legal contacts were informative. The experiment retained that parameter for the same physical attachment in a different simulated fixture. It used a wrist-only camera, no previous bounce experience for that policy instance and a new combination of gravity, ball and paddle mass, gain, drag, friction, contact damping and delay. The controller received no physics labels or measured contact events. The zero-memory arm still had the same designed bounce skill and table body map.

**Limits.** This is a test of transferring a learned calibration to a designed controller. The task switch was explicit and the bouncing rule existed before the switch. The tool angles have been studied before. One release per angle, a six-second cap and overlapping success patterns leave the benefits of precise angles, combining outcome signs and updating during the drop unresolved. The frozen controller also survived. This is simulation only. The video cannot establish hardware performance.

All 28 runs started from matched initial frames within each column. Regenerated commands matched the saved actions. A second world reproduced the trial tapes and verified contact and blade clearance. The film also rechecked the wrist RGB hashes and joint commands. Native runs took 375.48 CPU seconds including verification inside each worker.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional native regeneration for slots 0 through 3, example below
# .venv/bin/python -m scripts.continual.table_drop 0
.venv/bin/python -m scripts.continual.table_drop_score
.venv/bin/python -m pytest -q tests/test_table_drop.py
# .venv/bin/python -m scripts.continual.table_drop_film
```
