# Three predictions in continuous native play

**Median 17 versus 7.5 on 16 historical lateral starts.** The opponent physically answered 381 of 385 returns (98.96%), short of the 99% pilot criterion. Stop the proposed lateral extension. The [separate mixed test](../tt850_mixed_consensus/README.md) uses two launch rosters outside the four development panels. No fresh qualification.

| Earlier deck | Trio scores | Prior scores | Trio median | Prior median |
|---|---|---|---:|---:|
| TT775 | 19, 30, 74, 7 | 2, 27, 3, 38 | 24.5 | 15 |
| TT783 | 15, 1, 8, 20 | 6, 15, 39, 11 | 11.5 | 13 |
| TT786 | 62, 11, 51, 14 | 0, 8, 3, 13 | 32.5 | 5.5 |
| TT811 | 28, 40, 4, 1 | 7, 16, 4, 1 | 16 | 5.5 |

Five games reached 30 versus two earlier. Zero immediate failures versus one. Totals 385 and 193. The earlier player had 190 replies (98.45%). The four missed answers during new play preserved the count. TT786 index 1 recovered an opening fault and reached 62 across two points (41 + 21). TT786 index 5 earned 51 across three (4 + 20 + 27). TT811 index 3 earned 40 (6 + 34). Subsequent serves were unearned. All ended on arm fault.

From each older block's original timing state, play its first four lateral starts in order. Skip the intervening compact assignments on **both** branches. Recompute the timing update and every active joint command before reusing an earlier control, otherwise run live. All 16 trio games ran live. If the first sight projected outside 20 cm, average TT742, a local regression on projected flight, and its reflection-augmented counterpart. Apply ordinary timing and encoder feedback. No online updates to the three regressions.

The [paired audit](../tt851_transfer_audit/lateral.json) found 14 first differences. The new movement rescued the immediate failure. Both returned legally at the other 13. Later shots developed differently under the reactive opponent. Actual contacts spanned −35.9 to +34.7 cm across, 98.1 to 115.1 cm high. The trio paid 52 beyond ±30 cm. Height coverage remains narrow.

The same audit recomputed the online timing prediction on all 401 labeled opportunities. Carry reduced absolute error to .114 controls from .133 cold and .159 reset. None of the timing alternatives changed activation on that stream. The movement gain cannot be credited to the learned timing update.

[Protocol](protocol.json) · [Pilot](pilot.json) · [Controller](../../scripts/experimental/tt848_lateral_consensus.py). Run `python -m scripts.experimental.tt848_lateral_consensus 0 4` through block 3 and `report 4`. Saved records took 488 CPU seconds. Run `python -m scripts.experimental.tt851_transfer_audit lateral` for the paired, learning and coverage audit.
