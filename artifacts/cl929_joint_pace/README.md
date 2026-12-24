# CL929 · A continuous approach saved three returns and reduced command changes

[Protocol](PROTOCOL.md) · [Learning and motion](../../scripts/continual/joint_pace.py) · [Trials](../../scripts/continual/joint_pace_trials.py) · [Score](../../scripts/continual/joint_pace_score.py) · [Results](results.json) · [Tests](../../tests/test_first_move.py)

**Take the simpler join into full games.** The learner estimates the speed it would have needed from the first observed inward packet to reach the position requested at the later cue. Only completed examples supply the timing and joint displacement used to teach that relationship. The first packet produces a rate by local regression and the arm accelerates toward it over four cycles. At the cue a three-cycle blend starts at the last issued rate and corrects the remaining displacement. The integral leaves room for the original contact velocity. Short histories can still revise the stroke after four cycles.

Repeat the [CL928](../cl928_first_move/README.md) comparisons. Rechecked all 113 original contacts and outcomes at all three heights. All other roles use the new blend, including the no-anticipation controls. The original player is unchanged.

| Movement | Legal | Stable | Saved / displaced | Stable saves | Variation | Mean peak change | Squared second differences |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 89 | 84 | 0 / 0 | 0 | 3.45 | .232 | .279 |
| Join | 92 | 86 | 3 / 0 | 2 | 3.36 | .154 | .083 |
| Carry with correction | 92 | 86 | 3 / 0 | 3 | 3.36 | .154 | .085 |
| Fixed | 92 | 85 | 3 / 0 | 3 | 3.37 | .154 | .086 |
| Cold | 92 | 86 | 3 / 0 | 3 | 3.38 | .157 | .088 |
| Scrambled | 88 | 82 | 1 / 2 | 1 | 3.85 | .171 | .115 |
| Correction alone | 89 | 82 | 0 / 0 | 0 | 3.50 | .187 | .126 |
| Teacher with anticipation | 93 | 87 | 4 / 0 | 3 | 3.47 | .158 | .088 |
| Teacher at ordinary cue | 83 | 77 | 0 / 6 | 0 | 3.60 | .191 | .130 |

Carry won 13 of 30 flagged and 79 of 83 ordinary shots. Two of seven CL926 losses gained a return. All gains were on strong turns. The other 20 stayed at 18 legal. No new wins on the first follow-up. The direct carry rule passed the movement screen but tied fixed and cold on nominal wins. Teacher refitting itself supplied two stable saves on the 30 flagged shots. No further distillation. Join retained every original stable win and matched the corrected total with no differential inverse. Command changes are measured on the control tape with transitions to and from zero. Physical motion and live camera feedback need checking in [CL930](../cl930_pace_games/README.md).

Use the committed CL928 cuts. Run `python -m scripts.continual.native_batch joint_pace_trials 0 1 2 3` then `python -m scripts.continual.joint_pace_score`. Recorded CPU 83.22 s.
