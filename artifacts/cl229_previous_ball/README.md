# CL229 · A previous stroke can prevent a hard next ball

[Plan](PROTOCOL.md) · [Game adapter](../../scripts/continual/previous_ball.py) · [Reconstruction and scoring](../../scripts/continual/previous_ball_score.py) · [Results](results.json)

After [CL228](../cl228_body_start/README.md) showed little benefit from restoring the original practice posture, a separate review suggested changing the previous return. Of the 14 later balls with no legal path in CL227, 12 followed an earned stroke with a stable alternative. We included all preceding wins to measure what would be lost elsewhere.

Take each of 34 successful earned strokes in the CL225 online stream. Use the first other option in CL227 rank order that won on the original input and both ±1 mm offsets. That information is available only to a teacher. There were 30 interventions. Four cases without alternatives retain their old results, including two controls replayed unchanged. Reconstruct the observer from its full history before the game. Use exactly the original opening, opponent seed, camera controller and commands up to the selected cue. After changing the one stroke, let both players respond normally. Regenerate movement from public observations and the assigned rank, then independently reissue each completed game's commands. A no-playable-feed point preceding launch 3832 had no decisions or credit. Replay started at the actual playable point.

| Following shot | A | B |
|---|---:|---:|
| Interventions / eligible | 21 / 23 | 9 / 11 |
| Legal before → after | 11 → 11 | 4 → 5 |
| Saved / displaced | 4 / 4 | 4 / 3 |
| Saved among four-path failures | 4 / 10 | 1 / 4 |
| Multi-property changes before → after | 19 → 19 | 8 → 10 |
| Repeated changes before → after | 14 → 15 | 6 → 7 |
| Net after omitting best launch | −1 | 0 |

Every preceding stroke stayed legal and drew a physical reply. No changed next shot needed an opponent fallback. The alternative prevented losses on five of the 14 hard cases, at launches 15328, 9173, 4177, 4960 and 12658. The new physical reply differs from the original incoming ball. The result says nothing about whether the original was physically unreachable.

**Eight saves and seven displaced wins.** This passes the opportunity test across four distinct saved launches per panel. It fails the test for always substituting that alternative. Compare with the earlier [TT443](../tt443_continuation_value/README.md) continuation study. [CL230](../cl230_delayed_credit/PROTOCOL.md) tests whether a learner can predict the value of an action using both its immediate and subsequent awards. It also includes inputs on which choosing another path can lose the current return.

Run `python -m scripts.continual.previous_ball 0 4`, then `python -m scripts.continual.previous_ball 4 8`, then `python -m scripts.continual.previous_ball_score` in the CL161 environment. Play, native reissue and scoring used 553.74 worker CPU seconds. These single interventions on shared starts are paired observations. None qualifies as a new independent streak.
