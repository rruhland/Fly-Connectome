# Learn the receive after a previously earned opening

Training starts from the frozen TT458 direct controller, without TT459. The extra motor correction stays inactive until a real opponent delivery and a subsequent official legal arm return occur in the current point. It then learns from terminal misses on points with one or two earned returns. Each practice alternative must receive the identical later incoming ball and earn its own real legal landing before entering memory. A point-winning legal return qualifies equally with an answered one. The upper bound is nine short direct motor trials per eligible terminal miss; earlier successful actions get priority when the new state resembles them. Training uses simulated retries.

The earlier controller still issues its usual commands during each point. The new policy changes joint rates only in a local camera/encoder context of an acquired later movement, and for at most ten active clocks. Older paid approach cues bound how widely each new response can act. The independent test compares complete points and checks the exact issued-action and native-event prefix through the first real arm landing (or the entire point if the opening is missed). [Training implementation](../../scripts/experimental/tt461_next_return.py) · [Physical assessment](../../scripts/experimental/tt461_assessment.py)

## Frozen fresh transfer

Seven of the 13 eligible short-point misses produced an actual acquired later return during 77 physical practice alternatives. The frozen learned policy did **not** improve the independently assigned 24-start panel. It changed one game (12057, 6→5 legal returns) while keeping that opening and the other 23 points exactly intact. Across both policies there were 13 legal openings of 23 actual delivered first balls, with one absent delivery retained. Legal totals were 40/62→39/61, powered returns 39→38, median 1→1, and points of at least five returns 3→3. The altered shorter game did not lose a previously returned fingerprint-identical incoming ball.

The saved assessment paused at 7833 because a native own-half point and a net separation occurred in the same solver substep. The physical auditor had already scored 1 near and 2 opponent returns in both branches. Single-point grading now checks the actual terminal event and allows only a same-time diagnostic separation afterward. It retains the raw suffix in the tape and rejects later score events or time-advanced separation. The paired branches, roster, learned policy, and earlier rows were unchanged. [Exact crash receipt](fresh-first-missing-debug.json.gz)

## Complete course and retention checks

| Panel, 24 starts each | Legal returns / offers | Powered answers | Median returns | At least 5 | Paid first deliveries |
| --- | --- | --- | --- | --- | --- |
| Acquired practice cases | 57/78 → 68/88 | 55 → 65 | 1 → 2 | 4 → 4 | 21/23 → 21/23 |
| Previously assessed TT458 roster, not used for TT461 practice | 44/65 → 46/67 | 42 → 44 | 1 → 1 | 3 → 3 | 16/23 → 16/23 |
| Newly assigned TT461 roster | 40/62 → 39/61 | 39 → 38 | 1 → 1 | 3 → 3 | 13/23 → 13/23 |

All 72 paired points completed in assigned order and reproduced the complete opening prefix. In each panel one start had no legal far delivery. There were seven changes on the original practice roster and one each on the reused and new assessments. The reused roster produced one genuine transfer (11286, 1→3). Its first changed command was tick 164, and the actual second incoming ball had exactly the original far contact, separation and near bounce. The learner turned that shared missed ball into a legal return and got a powered answer. That isolated transfer and the practice gains did not improve the new panel.
