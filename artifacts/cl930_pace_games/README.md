# CL930 · Prior practice helped against a cold start, and frozen approach memory won more

[Protocol](PROTOCOL.md) · [Allocation](../tt2429_cl930_roster/allocation.json) · [Player](../../scripts/continual/pace_games.py) · [Replay](../../scripts/continual/pace_games_replay.py) · [Scoring](../../scripts/continual/pace_games_score.py) · [Results](results.json) · [Tests](../../tests/test_pace_games.py)

**Keep the original player for performance comparisons. Retain the continuous approach as a motion improvement.** In 24 new starts each, the pace learner with prior experience made 18 more returns than the same updating learner starting empty. Against the original it made 39 fewer. The frozen approach memory had the highest median, six. No player met the performance milestone.

| Player | Median | Total | First / last 12 | Best | Immediate faults |
|---|---:|---:|---:|---:|---:|
| Carry pace | 4.5 | 136 | 72 / 64 | 15 | 1 |
| Original | 4 | 175 | 103 / 72 | 20 | 1 |
| Fixed pace | 6 | 145 | 58 / 87 | 14 | 1 |
| Cold pace | 4 | 118 | 62 / 56 | 11 | 1 |

| Carry compared with | Longer / shorter | Net returns | Without largest gain |
|---|---:|---:|---:|
| Original | 9 / 12 | −39 | −50 |
| Fixed | 6 / 9 | −9 | −19 |
| Cold | 9 / 6 | +18 | +6 |

All four players use the same original direct stroke bank and carry the optical gain across launches starting from the same empty optical history. A frozen pace fit leaves that separate optical learner active. Every point starts with the ordinary shot. A follow-up can start moving once the earlier successful return has been credited, recovery is complete and the ball has begun moving inward. Apply [CL929](../cl929_joint_pace/README.md)'s continuous rate estimate and join it to the ordinary endpoint when the optical cue arrives. There is no differential pose correction or planning search. A label becomes available when the cue reveals the intended movement and the duration of the earlier phase. Use every such example for future predictions under carry and cold. Carry and fixed start with 159 examples from CL909. Unseen launch ids and fingerprints were reserved before play.

The transfer comparison against cold passed the paired screen on this roster. The comparison against fixed did not. A learning curve inferred from halves alone would be misleading. Fixed improved most in the second half. [CL932](../cl932_pace_credit/README.md) checks whether better estimates lead to more immediate wins. [CL933](../cl933_measured_approach/README.md) separates motion during identical incoming shots from the rest of the game.

## Verification and limits

Reissued all 96 policies on their recorded public inputs, reconstructed their histories and independently replayed 93 unique physical trajectories covering 70,055 steps. The only trajectory shared by all four was the opening failure. A separate launch had no playable initial feed in any condition and resumed at zero. Only legal arm returns increment the count. Each game continued to arm fault. The reactive opponent replied to all 574 legal arm shots. It selected an alternative once, during carry.

Carry saw 99 multi-dimensional changes and 59 repeated changes in 136 replies. Bounce x ranged from −.293 to .381 m, depth .273 to 1.278 m, pace 2.31 to 5.17 m/s and angle −16.86 to 24.28°. These results describe one setup and roster. Reachable-area coverage and population reliability remain unverified.

Across complete games, mean measured jerk relative to speed fell from 971 to 938 per second squared, a 3.4% reduction from original to carry. The gain during the approach was much larger. Median peak jerk in the first 24 recovery cycles remained near 9,200 rad/s³ in both. Carry policy inference p99 was 1.09 ms with no missed 60 Hz deadlines. The concurrent camera and policy loop missed 2,377 of 16,950 deadlines, p99 28.2 ms. Native simulation advanced at its own control clock. No physical test.

Recorded play, verification and scoring cost 2,050.35 CPU seconds. Reproduce in a disposable checkout with the CL914 environment and the committed roster. Regenerating the roster changes its allocation history.

```sh
python -m scripts.continual.native_batch pace_games 0 1 2 3
python -m scripts.continual.native_batch pace_games_replay 0 1 2 3
python -m scripts.continual.pace_games_score
```
