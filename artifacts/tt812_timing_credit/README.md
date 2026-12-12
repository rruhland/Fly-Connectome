# Learning timing from wins and mistakes separately

Rebuild the clock from the exact earlier 72 games, then update throughout the 24 TT811 starts. One arm only observes timing targets on successes. The other only observes targets on faults. This analysis was added during TT811 after the first two scores. Every movement and activation matched the primary, allowing reuse of every physical tape. Independent state, action and reward checks took 8.3 CPU seconds across the two controls.

| Clock | All 483 mean absolute errors in ticks | Eight slow | First 50 |
|---|---:|---:|---:|
| Carry | .102 | .273 | .096 |
| Wins | .101 | .348 | .090 |
| Faults | .106 | .312 | .101 |
| Locked | .102 | .276 | .096 |
| Cold on primary observations | .111 | .524 | .119 |

The last column for cold is measured on primary observations. All timing comparisons follow the primary path, including unchosen estimates. Earlier panel errors when first learned versus after TT811 were .111 → .109, .114 → .114 and .104 → .104. This is retrospective prediction retention. The combined learner met its narrow slow timing criterion, with very few such examples. It failed the two-sided motor benefit criterion. [Protocol](protocol.json) · [Summary](summary.json) · [Code](../../scripts/experimental/tt812_timing_credit.py)

Run `python -m scripts.experimental.tt812_timing_credit report` to recheck state and action traces.
