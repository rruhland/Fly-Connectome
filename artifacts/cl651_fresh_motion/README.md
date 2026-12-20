# CL651 · The apparent gain disappeared on 24 new starts

[Protocol](PROTOCOL.md) · [Roster](../tt2425_cl651_roster/allocation.json) · [Player](../../scripts/continual/fresh_motion.py) · [Exception](INTERRUPTION.md) · [Guard](../../scripts/continual/available_cue.py) · [Scorer](../../scripts/continual/fresh_motion_score.py) · [Results](results.json) · [Tests](../../tests/test_moving_forecast.py)

Use a single new roster, four active passes and independent native replays. All four policies made their only immediate failure on start 3. Across the remaining 23 starts, the main issue was converting later shots into legal returns. The opponent returned all 46 legal shots from the primary player. It missed once each against static and carry. Those points preserved the count through the new serve. All 96 games ran to actual arm failure.

| Arm memory and optical revisions | Total | Median | Best | Zeros | Second or later legal / offered |
|---|---:|---:|---:|---:|---:|
| Twice, carry all | 46 | 2 | 5 | 1 | 23/46 |
| Twice, reset body per start | 67 | 2 | 10 | 1 | 44/67 |
| Twice, frozen body | 51 | 2 | 6 | 1 | 27/50 |
| Carry, no revisions | 54 | 2 | 7 | 1 | 30/53 |

The primary scores in order were 2, 4, 0, 2, 1, 1, 1, 3, 1, 2, 2, 5, 2, 1, 3, 2, 2, 2, 1, 2, 2, 1, 1, 3. Only four of 70 approaches triggered revisions. Carrying the body cost three returns in the first half and 18 in the second versus reset. It lost five to static and eight to carry without revisions. Neither the [CL649](../cl649_moving_forecast/README.md) improvement nor a continuing advantage replicated. Stop this family. The reset player provides a useful control for within-game learning. These are simulated assisted policies, with a practiced effect library, public optical forecast, prior direction decisions and ready recovery. They do not meet the common learner objective.

## Opponent and timing

In 46 actual replies to twice, 33 changed multiple dimensions and 12 did so repeatedly. Lateral bounces ranged from −.278 to .482 m, pace from 2.30 to 5.47 m/s and angle from −15.7° to 15.8°. All chosen indices were zero. This sample cannot establish 99% reliability or full reachable coverage. Of 46 subsequent offers 42 made contact. Ten terminal failures landed on the arm's own half. Prioritize outgoing quality. Policy p99 was 1.79 ms and max 14.24 over 7,624 calls. Full loops exceeded 16.67 ms 1,304 times under concurrent load. The learner accumulated 244,780 scalar body labels, including correlated joints and intervals.

## Reproduction and correction

The unrevised player initially stopped on game 15 when its forecast had no arrival. We kept the original roster, repeated the comparator, checked the first 14 completed scores and training counts, and deferred only those unavailable initial estimates. Two deferrals occurred at ticks 346 and 347 of game 15. The guard was inactive on all three other variants, verified with guarded reissue. Details in the [interruption note](INTERRUPTION.md). For a new checkout use the saved allocation. Run `python -m scripts.continual.native_batch available_cue 0 1 2 3`, then slots 4–7, then `python -m scripts.continual.fresh_motion_score`. Allocation already exists. Completed records and scoring used 884.53 CPU seconds, excluding allocation and interrupted work. Primary implementation and verification. See the [memory intervention](../cl653_memory_fork/README.md).
