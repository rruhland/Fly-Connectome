# What happens after one rescue?

[Design](protocol.json) · [All continuations](summary.json) · [Source](../../scripts/experimental/tt884_handoff_survival.py)

Run every [TT883](../tt883_one_repair/README.md) repair from the start of its final point. Restore each game's own original memory and include updates from earlier points. The original player acts until the coached cue. Issue the demonstration through the legal award without a learning update. Verify exact event history. Immediately return to the online controller with its actual cameras, encoders, reference and memory. Allow the partner to react. Cap at 30 or arm fault.

| TT872 start (1-based) | Before | After including rescue | Further unaided returns |
|---:|---:|---:|---:|
| 2 | 9 | 30 | 20 |
| 4 | 9 | 30 | 20 |
| 5 | 22 | 23 | 0 |
| 6 | 18 | 30 | 11 |
| 8 | 0 | 3 | 2 |
| 9 | 5 | 30 | 24 |
| 10 | 21 | 25 | 3 |
| 15 | 18 | 30 | 11 |
| 16 | 14 | 30 | 15 |
| 20 | 0 | 30 | 29 |
| 21 | 4 | 30 | 25 |

Eight reached 30. All eight needed at least eleven further successes. This met the TT883 criterion for attempting to teach a repair. The interventions required knowing which shots would fail. These are capped diagnostics with zero qualification credit. See [TT885](../tt885_repair_contrast/README.md).

Run `python -m scripts.experimental.tt884_handoff_survival 0`, also 2 and 3, then `report`. Worker CPU time 385 s.
