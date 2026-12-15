# CL072 · First drops on four unseen twists under changed physics

[Plan](PROTOCOL.md) · [Trial](../../scripts/continual/unseen_drop.py) · [Scoring](../../scripts/continual/unseen_drop_score.py) · [Results](results.json) · [Earlier familiar twists](../cl070_first_roll/README.md) · [What the first impact taught](../cl073_impulse_roll/README.md)

**The wrist action from table tennis helped on all four releases.** With a correction from the first image the arm kept the ball up until the 12-second cutoff on every release. Leaving out the correction led to a drop after one or two verified flights. Both the simpler nearest action and the frozen version with a scaled correction also survived all four. Neither the additional precision nor within-drop updates met the criteria for a performance advantage.

| Physical twist | First image estimate | Scaled | Frozen | Nearest | None | Exact angle |
|---:|---:|---:|---:|---:|---:|---:|
| +.08 rad | +.0930 | 35+ | 34+ | 35+ | 2 | 35+ |
| −.08 rad | −.0914 | 38+ | 38+ | 38+ | 2 | 38+ |
| +.16 rad | +.1423 | 38+ | 38+ | 38+ | 1 | 38+ |
| −.16 rad | −.1769 | 35+ | 34+ | 35+ | 1 | 35+ |

Numbers count uninterrupted independently verified flights from release. Plus indicates the ball was still up. Each angle had a distinct seed and a new joint change to gravity, ball and paddle mass, servo gain and drag. With four combinations we cannot separate the effects. The initial rise errors from 120 mm were 24.9, 13.8, 35.0 and 26.6 mm with the scaled correction. Even the uncorrected control had small first-rise errors (13.5, 5.5, 15.8 and 15.5 mm). Measuring only vertical height would have missed the subsequent losses.

The CL071 two-variable inverse operated on the first 384 × 288 wrist RGB image without rounding. It learned the movement from table awards. The nearest comparator reused the original three preferences and selected ±.12 rad here. The ball tracking, 50 ms lead, calibration, assumed rebound and oscillator are supplied. The controller began with no stored bounce trials. No twist, contact, physics or simulator observation entered commands. The exact comparator alone had the twist for diagnosis.

The 20 recordings passed reissue from public histories for 11,724 commands. Each underwent native replay with independent verification against the rotated CAD assembly. Minimum modeled clearance from blade to gripper group was 2.48 mm. Simulation took 503.17 CPU seconds. A first construction check expected the unscaled mass on the physics-modified court and stopped before any trials. The corrected check verifies the base CAD mass and the specified multiplier on both simulated copies. The tests are simulated and do not establish taped-grip stability, real camera accuracy or physical safety.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional regeneration changes timing records
# for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.unseen_drop "$i" & done
# wait
.venv/bin/python -m scripts.continual.unseen_drop_score
.venv/bin/python -m pytest -q tests/test_unseen_drop.py
```
