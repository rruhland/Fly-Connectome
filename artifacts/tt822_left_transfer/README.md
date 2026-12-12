# Nine teaching movements transfer to later left-side shots

**Direct imitation earned 23 of 27 legal returns compared with 12 for the earlier learner.** A separate decision based on whether the earlier movements needed correction earned 20, with no lost successes. All 27 new commands were tested on the same native arrivals with a live camera and reissued through the award. They do not represent an uninterrupted streak. The shots use the left practice law, with different launches from the nine lessons. The original TT821 outcomes were available when designing the study.

| Actual receipts | Earlier motor | Imitation | Selective reuse |
|---|---:|---:|---:|
| First nine assigned points | 5/11 | 10/11 | 10/11 |
| Last nine | 7/16 | 13/16 | 10/16 |
| Gains | | 12 | 8 |
| Lost successes | | 1 | 0 |

For each of nine TT820 planning successes, store the observed camera track and the signed joint rates plus learned encoder feedback at each step. Start on a projected lateral position below −30 cm **at the first camera cue**. At each tick through +10 compare the current camera estimate of crossing time, location and speed with the nine tracks. Shift each drive by the difference in estimated time remaining, limited to 2.5 ticks. Average these interpolated drives with larger weights on similar camera observations. Subtract feedback from the current body at every step and clip commands. Stop on visible departure. No planner runs during student play.

The selective version activates only when at least half the weight at the first cue falls on movements that rescued earlier mistakes. Both variants passed the absolute movement criteria. Imitation was better overall, so there is no evidence of a scoring gain from that selection rule. The selection scores in this experiment are evaluated on fixed arrivals. The next study tests actual continuous play with live updates. Native testing took 154 CPU seconds.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt822_left_transfer.py)

Run `python -m scripts.experimental.tt822_left_transfer report` to check tape hashes and recompute the score.
