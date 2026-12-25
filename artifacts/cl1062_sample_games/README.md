# CL1062 · Better early estimates did not lead to more returns

[Protocol](PROTOCOL.md) · [Continuous play](../../scripts/continual/sample_games.py) · [Audit](../../scripts/continual/sample_games_score.py) · [Results](results.json)

Replay the same roster and hidden drives as [CL1059](../cl1059_body_games/README.md) after one [CL1061](../cl1061_opening_sample/README.md) movement on the current simulated drive. Give the learner only starting command, eight writes and nine encoder reads from a separate prior experience. No drive label. Every player updates its response during play and retains optical learning. Only the contents of long-term response memory differ.

| Stored response evidence | Gain MAE on first four moving writes, before → after | Total returns, before → after | Median after | Immediate faults after |
|---|---:|---:|---:|---:|
| Bounce and subsequent games | .301 → .067 | 18 → 17 | 1 | 2 |
| Subsequent games only | .309 → .083 | 25 → 19 | 1.5 | 2 |
| Fixed set of bounce lessons | .292 → .073 | 37 → 33 | 2 | 2 |
| No long-term response memory | .283 → .115 | 22 → 21 | 2 | 1 |

The fixed set beat the sample alone by 12 returns, with six left after removing its strongest gain. It introduced one immediate loss. Relative to the same prior without the sample, gains on starts 4, 8, 11 and 12 did not repay losses on starts 2 and 7. The combined memory entered games with the best mean estimate and finished with the fewest returns. So the CL1059 failure cannot be explained by incorrect initial recognition alone.

On the first 20 observations of each opening, the fixed set averaged .42 reversals vs 1.42 with no long-term memory, median jerk per speed 1110 vs 1149 per second squared. All 48 games replayed to arm failure. All 90 legal returns received replies. Of the 33 against the fixed set, 22 replies changed multiple dimensions. This reused panel and familiar interface cannot establish real-world ability or full opponent coverage. No extra calibration movement was executed inside a game. The [matched comparison](../cl1063_sample_cuts/README.md) separates movement errors from return quality.

Run `python -m scripts.continual.native_batch sample_games 0 1 2 3` then slots 4–7, then `python -m scripts.continual.sample_games_score`. Recorded Python work 482.08 CPU seconds.
