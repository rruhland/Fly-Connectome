# When should the arm commit to its finish?

**Stop this timing intervention.** Choosing the best of seven release times after seeing every award would recover only 2 of the 20 misses left by [TT995](../tt995_coached_field/summary.json). The learned rule lost a win and recovered none. The pilot tests when the arm stops updating its swing with incoming camera observations. Movement onset and the stroke library were held fixed.

| Release rule | Legal of 53 |
|---|---:|
| Original TT969 player, recorded native awards | 30 |
| TT995 coached field, default TT767 release | 33 |
| First crossing of 9.5, 8.5, 7.5, 6.5, 5.5, 4.5 or 3.5 controls remaining | 33, 33, 34, 34, 32, 31, 29 |
| Fitted stopping rule with only an intercept | 34 |
| Fitted stopping rule with the optical cue | 32 |
| Best of seven deadlines for each shot in hindsight | 35 |

The default waits until at least onset +10 before committing at 6.5 controls remaining. All seven alternatives can commit starting at +6. As in TT767, the estimate uses velocity toward the receiving plane at y = −1.53 m with a deadline at +20. Up to commitment, each incoming observation refreshes the same TT995 field. Commitment takes the current ten-command finish. Joint feedback continues after commitment. All 53 default rehearsal awards agreed with TT995. Only seven arrivals had different awards among the seven alternatives. Five default wins could be spoiled.

## How the policy learns to wait

The [Longstaff–Schwartz algorithm](https://doi.org/10.1093/rfs/14.1.113) and [open-source implementation](https://github.com/luphord/longstaff_schwartz/blob/master/longstaff_schwartz/algorithm.py) suggested evaluating sequential stopping decisions backwards. Here each rehearsal supplies binary awards for stopping now and for following the later fitted rule. At each threshold ridge regression predicts the difference from projected lateral position, height and three velocity components. Commit if the estimated gain is positive, otherwise wait. Multiple thresholds may pass on one camera update. The last threshold requires commitment. The fit uses only practice from other games, excluding all shots from the evaluated game. There were 23 contributing games. Replaying that rule forward, command by command, reproduced the selected deadline's entire drive for every case.

The [53 TT991 unusual approaches](../tt991_novel_transfer/README.md) were previously inspected. The [TT1020 referee](../tt1020_referee_cache/README.md) evaluates the assembled drives with simulated joint feedback. Drive construction uses archived camera and encoder histories. A live action could change those observations, especially around contact. This is a rehearsal of one family of finishes. It does not test alternative preparation, earlier onset, live play or online learning.

[Plan](protocol.json) · [Paired outcomes and choices](summary.json) · [Source](../../scripts/experimental/tt1045_optical_stopping.py) · [Tests](../../tests/test_tt1045_optical_stopping.py) · [Optical support analysis](../tt1046_clock_support/README.md)

Run `python -m scripts.experimental.tt1045_optical_stopping run` with the saved protocol. The pilot used about 15 CPU seconds.
