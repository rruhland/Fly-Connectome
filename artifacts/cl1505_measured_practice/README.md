# CL1505 · Does learning joint lag lead to better returns?

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/measured_practice.py) · [Training log](practice.json) · [Movements](measured.npz) · [Native comparison](../../scripts/continual/measured_practice_trials.py) · [Trials](branches.json) · [Scoring](../../scripts/continual/measured_practice_score.py) · [Results](results.json) · [Tests](../../tests/test_measured_practice.py)

**Reject this change.** Accounting for joint lag during practice earned one more nominal return than the earlier expanded motor on the weaker racket, with more measured reversals. Only one of the 24 openings worked at all three heights, the same count as before. On the ordinary racket the measured model lost four nominal openings against expanded.

## What the learner took from earlier play

Use the public joint measurements and practiced requests from [CL1497](../cl1497_optical_action/README.md), including faults. Omit revised strokes and incomplete central differences. At each intended meeting time interpolate the observed joint position and centered velocity. Keep 79 distinct pairs of inputs and errors across the 12 launches. For each joint, regress both errors on its two intended rates with a .002 ridge toward perfect tracking. This uses readings through two ticks past the last whole tick at or before the intended meet. These are historical movements. A real collision and the beginning of recovery could both affect the targets. The procedure lacks a way to distinguish these from the motor response.

During offline practice, predict the delivered position and velocity for each proposed command. Evaluate the face location, orientation and velocity there, including how rotation moves the contact point. Keep the commanded movement for limits, regularization and retrieval. With the error map zeroed, the objective exactly reproduces [CL1498](../cl1498_impact_speed/README.md) on test inputs. All 2,216 cues come from [CL908](../cl908_intercept_memory/README.md). A numerical teacher operates only during practice. The arm at play reads one local estimate from the resulting bank and emits bounded rates for five joints.

## Behavior on separate launches

Same 93 isolated CL510 opportunities, 24 games, two queued writes, initial public forecast only. None of the evaluation launches trained the body response or supplied movement examples. The weaker response anchor itself was estimated in earlier work on these development launches. Both prior banks matched their recorded commands, contacts, velocities, lengths and grades in all 372 nominal cases. Success at nominal height and ±1 mm counts as stable. The six-tick rate transition fell back to the earlier four-tick transition on 0, 7 and 10 of 93 strokes respectively.

| Practice | Weaker legal | Stable | Opening legal / stable | Ordinary legal | Stable | Opening legal / stable |
|---|---:|---:|---:|---:|---:|---:|
| [CL1493](../cl1493_interactive_credit/README.md) | 24 | 5 | 8 / 0 | 61 | 47 | 20 / 17 |
| Expanded terminal rates | 27 | 5 | 10 / 1 | 57 | 38 | 21 / 16 |
| Learned delivered movement | 28 | 7 | 9 / 1 | 56 | 43 | 17 / 15 |

Versus expanded, the learned model gained nine and displaced eight weaker replies. After excluding the best launch the difference was −1. Against CL1493 it gained 13 and lost nine. On the 23 matched opening exits against CL1493, median forward speed fell by .176 m/s and upward speed rose by .260 m/s. These are native evaluator measurements.

| Weaker racket | Issued turns | Measured turns | Measured RMS speed in rad/s | Measured jerk per speed in 1/s² |
|---|---:|---:|---:|---:|
| CL1493 | 1.31 | 5.94 | 2.71 | 785 |
| Expanded | 1.08 | 6.39 | 2.93 | 772 |
| Learned delivered movement | 1.15 | 7.45 | 3.03 | 825 |

Across all five joints, use the shared duration in each triple. The approach was shorter than on the training arm because of the two queued writes. The model trades pitch and drive under an assumption about one nominal instant, with no estimate of initial residual motion or the time interval over which the ball can actually touch. A next test should check how much **forward velocity at the patch** can vary at nearly unchanged face angle and contact location. No evidence here for online improvement or retention.

CPU 171.93 seconds for practice, native evaluation and scoring. Regenerate without these generated files in a disposable checkout using the native study environment.

```sh
python -m scripts.continual.measured_practice
python -m scripts.continual.measured_practice_trials
python -m scripts.continual.measured_practice_score
python -m pytest -q tests/test_measured_practice.py
```
