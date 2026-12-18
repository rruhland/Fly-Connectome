# CL537 · Observations from misses can train a shared encounter model

[Plan](PROTOCOL.md) · [Streaming model](../../scripts/continual/encounter_clock.py) · [Audit](../../scripts/continual/encounter_clock_score.py) · [Evidence](results.json)

Use the first closing observation within 23 cm of the blade center after three consecutive visible positions. Model motion of the blade center and normal from recent registered poses, with gravity compensation for the ball. Keep a short window of subsequent observations. Measure the time of closest observed approach, interpolating between samples when possible. Label a visible turn if a ball velocity projects above .25 m/s along the initial incoming-facing normal. This supplies a measured near approach even if the arm never reverses the ball. A negative turn label means no reversal was observed within the window. It does not establish a miss.

Write the timing residual and turn indicator to a two-output recursive ridge fit after the window ends. The evaluator separately uses native contact timestamps. All 93 CL486 opportunities received a window. All 13 previously missing CL532 labels had no observed turn, including eight physical hits and five complete misses. Eleven other faults had a visible turn. A turn alone therefore cannot be the reward.

Use 215 encounters from 221 CL405 and CL459 attempts for the prior. Evaluate the CL486 stream and independently restart from this prior on each CL524 drop. Use the wrist encoder from one tick before each write and the optical exposure four ticks earlier. Positions for labeling the old exposure interpolate the two adjacent available odd encoder poses. The controller never receives a simulator contact time. Predict first, then update after the closing window.

| Mean absolute error in 60 Hz ticks | Stationary face | Moving face | Continued | Frozen | Cold | Fixed height |
|---|---:|---:|---:|---:|---:|---:|
| Table, all 88 contacts | .667 | .138 | .273 | .279 | .197 | — |
| Drops, 60 of 73 contacts with timely reading | .455 | .276 | .225 | .214 | .271 | — |
| Drops, same 59 with static height available | .394 | .213 | .166 | .154 | .211 | .326 |
| First contact of each drop | .343 | .366 | .188 | .188 | .366 | .350 |

The table warning came only 2.5 ticks before contact at the median. The paired drop comparison excludes a difficult case where the height estimate was missing. The height comparator uses CL524's optical fit for the same exposure. The deployed controller also keeps a previous estimate between updates. The moving comparison uses a shorter optical history.

Mean squared error on predicting a turn was .0645 continued, .0651 frozen and .0976 cold on table. On 67 drop windows it was .0831 continued, .1087 frozen and .1062 cold. This is a descriptive observation, with 63 of the 67 windows positive. The residual more than doubled table timing error over simple motion extrapolation. **Stop the learned timing correction.** The simple moving comparison passed its separate criterion for [an actual drop test](../cl538_moving_encounter/README.md). Use the new windows for [signed feedback on faults](../cl539_miss_field/README.md).

Run `python -m scripts.continual.encounter_clock_score`. direct_motion proposed a common local reversal model and identified the encoder timing issue. Primary implemented closest-approach supervision, motion extrapolation and evaluation. 1.04 CPU seconds.
