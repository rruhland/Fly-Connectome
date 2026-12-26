# CL1265 · Earlier steering reduced edge failures but lost lift

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/approach_play.cjs) · [Replay](../../scripts/continual/approach_play_score.py) · [Results](results.json)

Use the current estimate of lateral motion and existing optical deadline, at five to eight reads remaining. The current joint proposal receives up to two counts of inward correction. No planned sequence, future commands or simulated contact evidence. All players keep optical and grip learning. Startup freezes joint adaptation after setup. Same 32 development drops and four holds that motivated the [preceding diagnostic](../cl1264_early_control/README.md).

| Controller | Powered second | Pair | Through fourth | Hits | Median / best | First failure at edge / weak hit | Eventual edge |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1253 balanced | 26 | 17 | 4 | 49 | 2 / 4 | 10 / 21 | 20 |
| CL1260 track | 26 | 16 | 4 | 48 | 1.5 / 5 | 8 / 23 | 18 |
| Approach | 26 | 18 | 3 | 51 | 2 / 5 | 5 / 26 | 14 |
| Reversed | 26 | 18 | 4 | 51 | 2 / 5 | 10 / 21 | 21 |
| Startup | 26 | 15 | 1 | 43 | 1 / 3 | 4 / 27 | 20 |

One missed start and no starts on holds each. Startup and reversed had a sustained preparation warning on 125307. Approach changed 126 writes on 23 drops. It gained pairs 125301, 125307 and 125330 over balanced, lost 125324 and 125335 and displaced fourths 125306 and 125328. Pairs on first, second, changed and restored drops were 3 / 2 / 7 / 6 vs 2 / 2 / 6 / 7. Matched rapid turns fell from 3.29 to 2.93/s and jerk per speed rose from 673 to 690/s². Outside the best room one fewer pair remains.

Joint adaptation gained three pairs and eight hits over startup, one pair and two hits outside the best room, losing pair 125322. Reversed matched the totals with more edges. End the steering experiment. Keep the balanced reference. The next bottleneck is preserving lift over successive contacts.

Run `python -m scripts.continual.native_batch approach_play 0 1 2 3` then `python -m scripts.continual.approach_play_score`. Python CPU 497.62 s generation and 153.27 s verification excluding Node.
