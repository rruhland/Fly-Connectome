# Transfer across the two wings of the table

Learn a reflection of the 960 older TT476 demonstrations. Use the sign pattern from TT47 and refit the yaw and roll offsets with the public optical paddle map. On a separate fifth of the examples, median reflected paddle position error relative to that same map was 5.5 mm, 90th percentile 8.9 mm. Reflect the rates and body observations before encoding the feedback drive. No hidden paddle pose enters the motor.

Test projected time, position and velocity at y = −1.53 m with the TT822 bounce estimate as an alternative regression input. Trigger from projected width beyond 20 cm at the **first** camera cue. Historical ordinary approaches on TT830's first 30 attempts per streak, including compact assignments. Roll through the first eleven camera estimates with TT806 feedback. Nominal rehearsal agreed with 334 of the 349 native baseline labels.

| Regression inputs and demonstrations | Rehearsal legal | Gained | Lost | Real lateral faults also fixed |
|---|---:|---:|---:|---:|
| Ordinary | 311 | 0 | 0 | 0 |
| Ordinary + reflection | 310 | 23 | 24 | 12 |
| Projected | 330 | 29 | 10 | 18 |
| Projected + reflection | 331 | 31 | 11 | 18 |

The main benefit was representing the projected flight. Reflection on its own was unhelpful. Each projection variant improved all four panels, but each exceeded the three-loss limit. Of the ten and eleven losses, only one was shared. That observation motivates [TT847](../tt847_projection_consensus/README.md).

[Protocol](protocol.json) · [Scores](summary.json) · [Source](../../scripts/experimental/tt846_wing_symmetry.py). Use `python -m scripts.experimental.tt846_wing_symmetry run`. Preparation 7.1 CPU seconds plus 56.7 for grading.
