# Does rehearsal catch failures on the rolling controller's own shots?

**The model got the total exactly right and ten individual judgments wrong.** On all 393 actual approaches from [TT747](../tt747_rolling_games/README.md) it counted 369 legal, missed five of 24 real faults and rejected five of 369 real wins. The 79.2% fault detection falls short of the assigned 80%. Win agreement was 98.6%. Treat nominal grades as screening evidence only. Require native checks for learning targets. All 24 openings were included, with one missed fault and two incorrect rejections.

The inputs to the rehearsal are 14 prior public camera and body packets followed by the 11 readings beginning at the first cue. Each attempt re-simulates the arm forward from the cue, retaining the actual incoming optical stream. TT742 and TT670 are unchanged. The rehearsal used 46.4 worker CPU seconds, plus 1.5 in the main process.

## Coverage of earlier demonstrations

We explored standardized nearest optical distance at cue +10 on both earlier ordinary-drive panels and took the same threshold of 0.5 into the rolling data. The distance is Euclidean in the six TT607 scaled coordinates. No incoming shot was excluded from scoring.

| Native archive | Flagged | Actual faults flagged | Median distance on wins | On misses |
|---|---:|---:|---:|---:|
| TT708 | 51/349 | 13/24 | .261 | .526 |
| TT710 | 45/344 | 14/24 | .257 | .533 |
| TT747 | 49/393 | 10/24 | .269 | .391 |

The flag captured fewer than half the rolling faults. Even this aggregate hides a difference in the assigned opponent conditions. On compact games it flagged six of twelve faults and 20 of 293 wins. On lateral games it flagged four of twelve faults and 19 of 76 wins. Median distance on lateral misses was .343 versus .357 on wins. The density explanation alone is weak there. These are descriptive comparisons on correlated receipts. The assigned condition is for diagnosis only.

[Protocol](protocol.json) · [Scores keyed by game, point and receipt](summary.json) · [Implementation](../../scripts/experimental/tt748_rolling_calibration.py)

```bash
python -m scripts.experimental.tt748_rolling_calibration run
```
