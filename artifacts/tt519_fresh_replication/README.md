# Independent 24-start test of the direct motor correction

On a reused development panel, conditioning the correction on the body state known before the decision raised the median from 1.5 to four. All six old paid openings also remained playable and scored. We froze both arms and played 24 previously unused, measured releases with new seeds, split evenly between compact and lateral opponent placements. All arms first reproduced a signed reference on the same native TT478 court. The stream runs across an opponent miss and stops only at an arm fault on a playable ball. [Prospective rule and assignments](protocol.json)

| Full streak statistic | Retained TT503 | TT518 |
|---|---:|---:|
| Median | 4.5 | 1 |
| Immediate faults | 2 | 4 |
| Legal returns | 146 | 72 |
| Physical opponent answers | 145 | 72 |
| Longest streak | 28 | 14 |
| Compact / lateral median | 5 / 4 | 1 / 1.5 |

All 24 initial physical arrivals compared exactly. The changed arm repaired zero and spoiled two of those opening payments. Four complete streaks increased, 17 shortened and three tied. The opponent answered 99.32% of the retained arm's shots (145/146, one miss, shot-level 95% Wilson interval 96.22–99.88%) and all 72 of TT518's. Shots within a game are correlated. These independent results rule out replacing TT503. They also show why a promising median in 12 starts needs testing on a new set. [All counts, assignments, widths and individual scores](results.json)

Issued-command replays verified the candidate's longest streak and the pair exhibiting its largest lost streak, including the incumbent tape for each case. The referee events, placements, point carry and physical clearance matched. Current encoder/reference feedback still belongs in the direct motor correction. The subject's own post-decision motion contains information that the earlier fitted rule failed to recover from the initial pose and subsequent ball trajectory alone. This experiment does not establish that every alternative use of short-term memory would fail. [Signed native records](signed-replay.json)

Use the single-thread EGL project environment. Run `python -m scripts.experimental.tt519_fresh_replication incumbent` and `python -m scripts.experimental.tt519_fresh_replication decision` in separate processes. Recount every result and replay the selected command tapes with `python -m scripts.experimental.tt519_native_report --verify`.
