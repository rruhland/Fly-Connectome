# The slow movement improved complete play on the weaker roster

**Median 18, 766 legal returns and no immediate failures** on the same 24 historical TT615 assignments as [TT756](../tt756_motor_replication/README.md). The arm stayed on TT754 fixed except for the cue +6 slow trigger in [TT767](../tt767_slow_live/README.md). No changed wide-shot rule, online updates, planning teacher or simulator state in the policy. The learner's movement field uses 14,856 readings from the original 960 earlier demonstrations. [TT766](../tt766_continuous_drive/README.md) describes training.

| Fixed policy on TT615 | Median | Compact median | Lateral median | Returns | Immediate failures |
|---|---:|---:|---:|---:|---:|
| TT553 | 3 | 4.5 | 3 | 137 | 5 |
| TT708 | 7 | 24.5 | 2 | 320 | 6 |
| TT754 | 7 | 12.5 | 4.5 | 317 | 2 |
| TT768 | 18 | 24.5 | 13.5 | 766 | 0 |

The score improved on 12 assignments, declined on one and tied on eleven against TT754. Nine games contained no trigger, so their exact records were retained after replay of all active commands. In 15 newly simulated games the first changed movement saved seven former failures, kept six former successes and failed twice where the old stroke had failed. These first changes had matching TT767 signed actions and legal outcomes. The new stroke earned 25/30 in actual play. Only the first difference in a point is on a guaranteed identical trajectory.

TT478 answered 765/766, or 99.87%. Its single miss preserved the count through the next serve. The 790 offered balls included 231 left, 337 middle and 222 right. The measured receive line spanned x from −0.335 to 0.351 m. All 24 streaks closed on actual arm failures. Seven reached 30, six of them compact. The two longest scored 159 and 137. The report checks assignment, events, native counts and command replay within the movement windows. Neither long game has an independent full command and clearance witness. These are historical fixed results. The separate [101-return online witness](../tt754_tolerance_course/VERIFIED.md) still stands.

[Protocol](protocol.json) · [Scores, geometry and first changes](summary.json) · [Code](../../scripts/experimental/tt768_slow_games.py)

The four workers used 861.6 CPU seconds including checks on reused games, excluding original donor simulation. New games log outgoing camera readings. Reused records retain their original observation windows. Use the [TT765 commands](../tt765_slow_teacher/README.md) with `m=scripts.experimental.tt768_slow_games`.
