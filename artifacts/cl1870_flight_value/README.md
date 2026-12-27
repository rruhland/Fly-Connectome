# CL1870 · Can a visible lesson improve a later choice?

**The additional memory changed one decision against frozen and tied at 74 powered lifts.** At 84, using only the Ready key for retrieval looked more promising. [Matched comparisons](../cl1873_credit_randomization/README.md) isolate how much of that score came from updating. Always taking the combined response when available earned 88. Keep the standard player.

## Which information can the learner use?

Use the [CL1869](../cl1869_cycle_entry/README.md) trajectories. Across 48 original drops the learner reached entry 22 times, giving 44 paired observations of the consequences of landing and combined feedback. Estimate power counts from [optical motion](../cl1862_arc_balance/README.md) and encoders. For the two subsequent panels, each of six four-drop histories per panel starts with those 44 examples. The first 48 drops supplied the only practice. Do not carry experience between histories. Observe exactly one selected action's result after each subsequent eligible release. Never treat a missing lesson as failure.

The learner predicts two values by Gaussian process regression, with a shared kernel for the difficulty of a drop and extra covariance for a repeated action. The [readout](../../scripts/continual/flight_value_score.py) stops before requesting a different movement and checks identical features across both branches. It uses scaled Ready body response and pose, encoder position and last increment, optical ratio, estimated period, phase and side. Both motors continue adapting their joint estimates. The model selects combined for a predicted gain over .05. It can only decide after the same entry condition as the combined motor. Ready limits retrieval to preparation measurements but retains this entry condition.

The camera ordered all eight unequal practice outcomes correctly. Their actual totals were 48 landing vs 45 combined on those 22 drops. On the 25 subsequent entries the direction reversed to 55 vs 70. The camera ordered all twelve unequal outcomes correctly and called two changes on ties. Accurate retrospective labels did not ensure a transferable prediction.

| Choice | Varied / changing | By slot | 45 / 50 floors | Reached 1 / 2 / 3 / 4 / 8 | Combined choices | Turns measured / issued | Jerk per speed |
|---|---:|---|---:|---|---:|---:|---:|
| Landing | 34 / 39 | 19 18 20 16 | 70 / 70 | 40 22 11 0 0 | 0 | 28 / 34 | 489 |
| Combined | 36 / 52 | 27 18 25 18 | 76 / 76 | 40 23 13 7 0 | 25 | 32 / 37 | 531 |
| Online | 34 / 40 | 19 18 21 16 | 71 / 71 | 40 22 12 0 0 | 2 | 29 / 34 | 495 |
| Frozen | 34 / 40 | 19 18 21 16 | 71 / 71 | 40 22 12 0 0 | 3 | 31 / 37 | 498 |
| Reversed new labels | 33 / 40 | 19 18 21 15 | 67 / 67 | 40 22 11 1 0 | 10 | 29 / 35 | 510 |
| Ready | 35 / 49 | 26 19 21 18 | 78 / 78 | 40 23 12 5 0 | 13 | 29 / 34 | 509 |
| Ready and encoders | 34 / 40 | 19 18 21 16 | 71 / 71 | 40 22 12 0 0 | 3 | 31 / 36 | 497 |
| No paired practice | 34 / 39 | 19 18 20 16 | 70 / 70 | 40 22 11 0 0 | 2 | 30 / 38 | 493 |
| Best in hindsight | 37 / 53 | 27 19 25 19 | 82 / 82 | 40 23 15 7 0 | 10 | 30 / 32 | 506 |

Every median was one. Both online and frozen took the combined action on 182006 and 186307. Only frozen took it on 182008. Turning off the extra features improved initial behavior, but most opportunities came on arrivals without previous outcomes in that history. On this set even perfect selection could only gain two powers over always combining. Jerk normalized by speed is duration weighted across five axes. Online speed was 19.32°/s vs 19.38 landing. Mean travel over 23 matched complete half-second tails was .25° for both and .52° combined. All results use previously studied setups. No real or new robot actions. CPU 4.44 s.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/flight_value.py) · [Tests](../../tests/test_flight_value.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.flight_value_score
.venv/bin/python -m pytest -q tests/test_flight_value.py
```
