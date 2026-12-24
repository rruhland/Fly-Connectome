# CL905 · Learning from wrist images reduced immediate failures after a grip change

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/visual_prediction.py) · [Play](../../scripts/continual/visual_prediction_play.py) · [Native replay](../../scripts/continual/visual_prediction_replay.py) · [Scoring](../../scripts/continual/visual_prediction_score.py) · [Results](results.json) · [Tests](../../tests/test_visual_prediction.py)

**Online learning helped on this roster. Prior wrist practice gave no overall advantage.** Each player faced the same 24 fresh starts with memory carried through seven unannounced changes. The practiced online player returned at least one shot on all seven first games after changes. Following the last impact alone missed four of those openings. All four players still had median two. The longest streak was ten. No qualification or hardware claim.

| Opening rule | Returns | Immediate failures | Best | First games after changes, in order | Six restored games, total |
|---|---:|---:|---:|---|---:|
| Last readable impact | 53 | 5 | 6 | 0, 0, 2, 2, 0, 0, 2 | 20 |
| Fixed practiced prediction | 49 | 4 | 6 | 1, 4, 2, 2, 0, 1, 2 | 18 |
| Online from zero coefficients | 65 | 2 | 10 | 0, 4, 2, 2, 2, 1, 2 | 20 |
| Online from practice | 65 | 2 | 9 | 1, 7, 2, 2, 2, 1, 2 | 18 |

Compared with last impact, the practiced online player improved five streaks, shortened two and retained five extra returns after removing the largest paired gain. It saved four openings and gave one up on the very first start. That prediction was −.132 rad and the visible miss yielded +.004 rad. The restored openings survived, though one restored game fell from six to four. Compared with fixed predictions, the net gain of 16 remained nine after removing the largest gain. Compared with cold online, the early lead of three returns over nine games disappeared over the remaining fifteen. Removing its best paired gain leaves the practiced player three behind cold. This single history gives little reason to prefer those practiced coefficients.

## How the player changes

At launch a 384 × 288 wrist image supplies blade angle relative to the handle and log solid angle. A linear fit maps these to the deflection estimate inferred from public ball tracks and joint readings. We initialized it on 43 image and impact pairs from CL087, CL088 and CL101. The two updating players add one regression observation after a game with evidence, using the median readable impact. The practiced online player saw 78 estimates over 24 games, including the two immediate failures. Its fit changes without a success label. Cold retains the feature scales and full table motor practice. Only the opening predictor is locked in the fixed comparison.

The opening prediction picks the closest cancelling roll adjustment among 0 and ±.16 rad. Afterward all players use the latest readable impact for the next movement. All retain CL486 incoming optical revisions, task cues, recovery and direct five-joint commands. The body adjustment is still a choice among three corrections. It does not demonstrate general continuous adaptation or independent acquisition of the stroke. Different histories can change subsequent optical corrections even when two players choose the same roll. Matching the nearest simulated adjustment on 23/24 openings for both online players is a diagnostic. The simulator angle never enters the fit or player.

## Coverage and audit

The compact synthetic 124° camera moves by up to four mm per axis and a rotation vector with components up to six degrees. Its distinctive blade and handle colors simplify perception. Existing external tracking supplies the ball. The grip changes every three games as specified in the protocol. These conditions test a narrow body change with camera variation. They do not validate a real wrist image, rapid changes within a game or transfer to bouncing.

The reactive opponent answered 65/65 practiced online returns. Replies covered lateral bounce −.362 to +.410 m, depth .375 to 1.259 m, incoming longitudinal speed 2.28 to 5.04 m/s and angle −19.6° to +17.1°. The audit counted 45 simultaneous changes and zero alternative selections. This sample cannot establish full reachable coverage or a population reply rate. Cold had one opponent miss, preserving the count through the new serve. All 96 games ended on arm faults.

| Player | Opening joint travel (rad) | Opening absolute second differences (rad) | Full game travel/s | Absolute second differences/s | Reversals/s |
|---|---:|---:|---:|---:|---:|
| Last | 1.437 | .1792 | 2.570 | .572 | 7.91 |
| Fixed | 1.428 | .1787 | 2.585 | .568 | 7.96 |
| Cold | 1.428 | .1790 | 2.768 | .590 | 8.12 |
| Practiced online | 1.429 | .1790 | 2.775 | .588 | 8.17 |

The first 20 readings had zero reversals above .001 rad per step for all players. Full-game averages weight each game equally. The practiced player moved more per second and reversed slightly more often than last impact. The games differed in length and shots. Real servo settling remains untested.

We checked the [allocation](../tt2426_cl905_roster/allocation.json) and 2,863 source hashes. Reissuing every decision from observations reproduced commands, memory and wrist images. A separate batch fit using only earlier games verified predictions. Independent native physics replay verified scores over 54 distinct trajectories and 20,913 steps. Reuse required identical points including commands, observations, placements and events apart from timing measurements. The 96 runs together represent 35,817 steps. Recorded CPU time was 936 seconds.

In a disposable checkout retain the committed allocation and practice files. Set PYTHONPATH=.:src, MUJOCO_GL=egl, PYOPENGL_PLATFORM=egl and single-thread BLAS. Play resumes saved blocks. To regenerate all games, first move the play and wrist files outside that checkout. Replay and scoring rewrite outputs with new timing data.

```sh
python -m scripts.continual.native_batch visual_prediction_play 0 1 2 3
python -m scripts.continual.native_batch visual_prediction_replay 0 1 2 3
python -m scripts.continual.visual_prediction_score
```
