# CL932 · Continued learning predicted the next movement better, but won no extra first exchanges

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/pace_credit.py) · [Results](results.json.gz) · [Tests](../../tests/test_pace_games.py)

**Change the learning target before tuning the timing again.** For each [CL930](../cl930_pace_games/README.md) player with a learned approach, read the actual stream of optical observations and stroke plans. Predict the intended average rate from the first inward packet before adding the example to the fit. Evaluate each predictor on the same input history, including turns that ended in a loss. Reproduce each player's logged prediction exactly.

| Recorded history | Queries | Carry error | Fixed error | Cold error | Predict zero |
|---|---:|---:|---:|---:|---:|
| Carry | 135 | .00994 | .01030 | .01363 | .04070 |
| Fixed | 143 | .00993 | .01027 | .01301 | .03916 |
| Cold | 117 | .00968 | .01008 | .01370 | .03938 |

Errors are mean five-joint Euclidean distances in radians per control cycle. On the carry history, continuing improved error by 3.4% against fixed and 27% against starting empty. Both carry and fixed predicted 108 of 109 resolved pan signs correctly. Cold predicted 100. On the first twelve launches, carry was nearly level with fixed at .00960 vs .00961. In the second twelve it was .01033 vs .01107. Recall error on the old CL909 training samples went from .00546 to .00520 after adding this carry history. This is an in-sample memory check. It does not test old skill execution after switching tasks.

## Where scores diverged

Find the first different issued movement in each paired game, check all prior observations and compare actual opponent contact and incoming table bounce for equality. The launch with an immediate failure never diverged in any comparison. On the other 23 launches each comparison had **zero immediate wins gained or lost**. Both players returned the first affected shot in 21 comparisons with original, 20 with fixed and 21 with cold. Both failed on the rest. All differences in total returns came after both had succeeded on that shot.

Carry accumulated 39 fewer returns than original, nine fewer than fixed and 18 more than cold. Different actions can change outbound flight and subsequent opponent replies. The first-divergence test cannot isolate all later effects or establish that none of the later shots benefited. The error metric rewards matching a prior plan even when that plan is ineffective. A more useful next target would predict the physical outcome of a changed action, including whether the arm can recover for the opponent's reply. [CL933](../cl933_measured_approach/README.md) measures the motion benefit.

Run `python -m scripts.continual.pace_credit` on the archived games. Recorded CPU 1.93 s.
