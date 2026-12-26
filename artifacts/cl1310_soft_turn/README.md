# CL1310 · Smoother actual motion costs one pair

[Protocol](PROTOCOL.md) · [Command limit](../../scripts/continual/soft_turn.cjs) · [Simulation](../../scripts/continual/soft_turn.py) · [Replay](../../scripts/continual/soft_turn_score.py) · [Data](results.json)

**Rapid measured arm reversals fell by 21%, with one fewer powered pair.** Keeping earlier wins matters, so this stays a research variant. The simulated shoulder, elbow and wrist pitch increments can change by at most eight encoder counts from the previous increment during play. The absolute speed limit is also eight counts per exchange. Zero is always feasible. The limiter can shorten or suppress a request, never reverse its direction or force the arm to move. The learner receives the actual bounded reference. All previous limits remain active.

| Across 32 development drops | Original online | Limited online | Original fixed ratio | Limited fixed ratio |
|---|---:|---:|---:|---:|
| Powered seconds | 21 | 21 | 23 | 23 |
| Consecutive pairs | 3 | 2 | 1 | 0 |
| Rapid measured turns/s | 2.07 | 1.64 | 1.27 | 1.05 |
| Median jerk per speed, /s² | 574 | 553 | 524 | 514 |
| Pitch changes in increment above eight counts | 145 | 0 | 121 | 0 |
| Sustained warnings | 0 | 0 | 1 | 1 |

Compare motion within each row of matched experiments, over 23.17 s online and 22.80 s with a fixed optical ratio. Across full pitch command histories the sum of squared second differences fell 26% online and 27% fixed. The new limit intervened at 95 online and 82 fixed-ratio ticks. All four held controls per method stayed inactive. All missed start 129628. Joint learning and grip updates remained active throughout. Learning the rebound estimate traded two seconds for two pairs with the limit, for equal total hits. The fixed-ratio warning was on 129625.

Both limited variants lost the same pair on 129603. The difference already existed at Ready in the online comparison. Each pitch joint began seven counts away from the original start, even with an unchanged physical grip. A different flight lesson had changed the mount estimate from −1.08° to +.91°. This association motivates [CL1311](../cl1311_grip_residual/README.md). Earlier movements can affect later settings through the mechanics and memory, so the lost pair cannot be assigned to a single limited tick.

Run `python -m scripts.continual.native_batch soft_turn 0 1 2 3` and `python -m scripts.continual.soft_turn_score`. Generation 307.79 and verification 113.23 CPU s. No real motor output or physical validation.
