# How much correction survives the drive limits?

**The original inverse reduced the entire response to fit one component.** The requested translation was 25 mm down, projected along the face. The TT750 learned linear response predicted 18.65 mm after regularization on TT747, then only 4.47 mm after uniform scaling. A bounded linear least-squares inverse predicted 11.93 mm under the same maximum change of 0.4 per joint drive. This explains part of the gap before considering physical model error.

All policies read the same inputs at cue +10. The bounded solution minimizes the same quadratic drive and optical pose error with each variable limited independently. No different strokes are rehearsed by the actor. To separate the effect of direction from the larger total effort, also shrink the bounded answer to the norm of the globally scaled answer. Grades below use rehearsal starting with actual public body and camera histories through +10.

| Historical receipts flagged at −55 mm | Unchanged | Global scaling | Opposite | Bounded | Bounded at matched norm |
|---|---:|---:|---:|---:|---:|
| TT747 rolling / 26 | 12 | 17 | 9 | 19 | 19 |
| TT710 drive / 25 | 13 | 13 | 10 | 17 | 16 |
| TT708 drive / 23 | 12 | 16 | 7 | 17 | 15 |

The bounded change gained ten and lost three versus scaling. Median predicted response after bounding was 12.29 and 12.03 mm on the two drive cohorts versus 4.73 and 4.54 mm after scaling. Matching total effort reduced that response to 6.47, 6.84 and 6.31 mm in row order. On the three previously tested movements, the model agreed with 75/78 actual grades in TT750 and 64/75 in TT751. That imperfect agreement motivates [TT753](../tt753_native_allocation/README.md) on the remaining historical TT708 arrivals. Grading and preparation took 6.0 CPU seconds.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt752_bounded_response.py)

```bash
python -m scripts.experimental.tt752_bounded_response run
```
