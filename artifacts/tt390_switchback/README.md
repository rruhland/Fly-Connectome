# TT390 switch-back — real recovery from lag to unchanged timing

The direct pupil removed its learned two-control phase advance during the first full game after an unannounced return to nominal timing. It switched at control 68, 1.13 simulated seconds after launch and after 15 informative new encoder transitions. The next seven practice games matched nominal exactly. Freezing that recovered state preserved all eight independently assigned nominal held games. [Fixed switch-back protocol](protocol.json) · [Matched results](results.json)

This is the actual endpoint from the delayed TT390 practice, with evidence accumulated over 414 informative transitions. It is not a nominal-only classifier or a preset two-control software parameter. The only change was restoring the normal physical command path in the evaluator. The pupil retained its learned timing evidence, saw only its ordinary cameras, encoders and issued commands, and continued the same update through all eight prescribed practice games. The near arm remained a direct one-command readout with no planner or teacher. [Original delayed and nominal study](../tt390_adaptive_direct/README.md) · [Full switch-back practice tape](practice-restored.json.gz)

In the first practice game, 14124, the old delayed estimate phase-advanced 27 decisions before returning to zero. The two game tapes differed on 45 overlapping issued controls and in point length (102 vs 99 controls). Both had zero own and one far return. The other seven practice tapes matched the nominal command, sensor and physical-event streams. The course ended at 3 own / 10 far returns in both branches. [Point ledger](results.json)

On the unchanged original TT388 held assignments, every issued command, camera/encoder reading, native referee event and final point score matched the unchanged nominal pupil. Both made 3 own and 11 far returns, with a median of zero. No held timing update was allowed. This tests recovering nominal behavior after delay, not a gain in ordinary skill or the effect of other physical changes. [Frozen restored held tape](held-restored.json.gz) · [Original nominal comparison](../tt389_actuator_delay/held-pupil-lag0.json.gz)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt390_switchback
```
