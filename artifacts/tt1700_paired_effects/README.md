# Does a measured joint response transfer to another incoming ball?

On each of 202 recorded rapid approaches, the [practice runner](../../scripts/experimental/tt1700_paired_effects.py) replayed the ordinary stroke from control six. It then tested the TT1630 posture alone, positive and negative changes to each joint, and four earlier random adjustments. These 3,232 training-referee trials hold the arriving ball fixed. The first 122 arrivals supplied training labels. The last 80 from TT1543, TT1605 and TT1652 shared no launch or release with training. These rosters have been studied before.

| Faults with any legal alternative | Training / 58 | Held / 35 |
|---|---:|---:|
| Original posture | 7 | 7 |
| Ten single-joint changes | 20 | 11 |
| Four earlier random offsets | 15 | 13 |
| Union | 22 | 15 |

## Coordinated correction

[TT1701](../../scripts/experimental/tt1701_inverse_effect.py) used paired physical measurements to estimate the change in two contact offsets and three departure velocity components. A damped inverse targeted a centered return. The diagnostic teacher sees the outcomes on that very approach and leaves legal postures untouched. At deployment the proposed learner instead estimates an edit directly from earlier demonstrations using kernel ridge. One version adds the forecast for the uncorrected equilibrium using the TT1380 motor model and TT1065 blade geometry.

| Action over 80 held arrivals | Always apply | Only on TT1546 warning |
|---|---:|---:|
| Incumbent | 45 | 45 |
| Plain equilibrium | 18 | 38 |
| Diagnostic teacher | 28 | 45 |
| Mean training edit | 20 | 41 |
| Public features | 19 | 41 |
| With uncorrected motion forecast | 18 | 39 |
| Reverse forecast edit | 14 | 37 |

Even the teacher displaced five wins while saving five on warnings. The student with forecast displaced eight and saved two. Stop replacing the whole stroke with this equilibrium. [TT1702](../tt1702_elbow_timing/README.md) instead examines one part of the incumbent movement.

[Protocol](protocol.json) · [Practice outcomes](practice.npz) · [Approaches](summary.json) · [Correction protocol](../tt1701_inverse_effect/protocol.json) · [Corrections](../tt1701_inverse_effect/summary.json)
