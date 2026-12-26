# CL1340 · When can the learner still correct a bad return?

[Protocol](PROTOCOL.md) · [Timing and search](../../scripts/continual/drift_window.py) · [Results](results.json)

**An offline teacher found 13 extra robust powered hits with edits starting at activation. Only four remained available in the search starting at the first camera measurement of sideways speed.** All 29 activated [CL1338](../cl1338_exchange_effect/README.md) histories had both an upward measurement after descent and a drift estimate. Three releases never activated.

| Earliest pitch edit | Nominal hits | Robust hits | Robust pairs | Robust hits during change |
|---|---:|---:|---:|---:|
| Original motion | 31 | 25 | 8 | 4 |
| Activation | 41 | 38 | 12 | 11 |
| First visible ascent | 34 | 29 | 9 | 5 |
| First drift measurement | 33 | 29 | 9 | 5 |

The [CL1324 search](../cl1324_lift_window/README.md) uses physical foresight, retaining earlier commands, pan, roll and expiry. Score the first two consecutive powered contacts after the passive drop. Robust counts take each offer's minimum across nominal and ±60 mm/s changes in the ball's outgoing vertical speed at contact two. No original robust wins lost. On 14 weaker activated drops the earliest edits raised robust hits from four to 11, still zero robust pairs.

This finite search gives neither a ceiling nor an executable policy. The small late gain favors using previous flights and earlier cues for preparation. Retain later evidence for the next drop.

Run `python -m scripts.continual.drift_window`. Recorded CPU 15.72 s excluding compiler.
