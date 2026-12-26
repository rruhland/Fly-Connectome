# CL1132 · Learning from missed starts improved timing on two later releases

[Protocol](PROTOCOL.md) · [Passive estimator](../../scripts/continual/quiet_rebound.py) · [Player](../../scripts/continual/quiet_rebound_play.py) · [Replay](../../scripts/continual/quiet_rebound_score.py) · [Results](results.json) · [Tests](../../tests/test_changed_ball.py)

Wait until the entire simulated attempt has ended. Require no verified start, no active request and unchanged issued joint targets. When the side camera saw a clear descent, a low, a rise and a second confirmed low, estimate rebound from the visible interval and initial fall distance using curvature learned from table play. Feed this single observation into [CL1128 recall](../cl1128_changed_ball/README.md) on subsequent offers. The learner never receives a held label or contact truth. Hand checks and commanded posture during a denial stay identical.

| Archived panel | Missed starts | Passive estimates | Mean absolute ratio error | Estimates on held descents |
|---|---:|---:|---:|---:|
| CL1094 | 0 | 0 | — | 0/4 |
| CL1096 | 6 | 6 | .019 | 0/4 |
| CL1124 | 10 | 6 | .025 | 0/4 |
| CL1128 | 5 | 3 | .049 | 0/4 |

On CL1128 two passive observations preceded 112808 and one preceded 112816. Both occurred after restoring the original ball. Opening timing error fell from 35.2 to 8.4 ms and from 72.3 to 18.0 ms respectively. The first offer's rebound estimate changed from .817 to .688 against .64 and the second from .570 to .726 against .75. The shared population estimate averaged 31.7 ms error on the same two offers and still produced one more hit.

The two opportunities yielded three active strikes both before and after learning. Over all 32, both players scored 23 active seconds, five consecutive pairs, two through fourth, 32 total hits, five misses and one open trajectory. All four holds stayed inactive. A new preparation flag appeared on 112809. On matched movement, measured jerk per speed fell from 656 to 648 and rapid turns rose from 2.02 to 2.09/s. No promotion. The public recording lacks a roster of failed starts. An apparent rebound can be misleading under hidden support or when tracking switches objects. This evidence cannot authorize motion.

Run `python -m scripts.continual.native_batch quiet_rebound_play 0 1 2 3` then `python -m scripts.continual.quiet_rebound_score`. Generation 153.83 and replay 41.88 Python CPU seconds.
