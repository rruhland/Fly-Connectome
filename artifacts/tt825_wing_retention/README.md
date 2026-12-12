# Testing the old movement after left-side practice

On 60 old first-cue left arrivals the earlier player scored 51. After TT823 live practice the online selector switched to the new movement on 43 of them. That saved four shots and spoiled eight, including an opening. The initially locked selector switched on only two. It rescued one and spoiled none.

| Decisions on the same incoming shots | TT775 | TT783 | TT786 | TT811 | All | Gained | Lost |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 11 | 21 | 13 | 6 | 51 | | |
| Always use new left movement | 10 | 20 | 12 | 5 | 47 | 5 | 9 |
| Before TT823 updates | 11 | 21 | 13 | 7 | 52 | 1 | 0 |
| After TT823 updates | 10 | 20 | 12 | 5 | 47 | 4 | 8 |

The motor for familiar shots stayed intact. The selector learned to invoke a movement outside the conditions where it was reliable. **Both unconditional use and the updated switch failed retention.** The earlier selector started with eleven competence records from the broader practice course. It had no record of its extensive earlier success on ordinary deliveries. [Restoring that experience](../tt826_prior_recall/README.md) changes the result.

Use the first 30 opportunities of the 96 historical TT806 and TT811 games. Restore the signed actions up to each eligible first cue and use the TT822 learner with live camera from there to award. Reissue every changed tape. Evaluate alternate selectors using the exact paired outcomes, preserving the old timing on unchanged actions. This estimates individual decisions only. Replay used 843 CPU seconds.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt825_wing_retention.py). Run `python -m scripts.experimental.tt825_wing_retention report`.
