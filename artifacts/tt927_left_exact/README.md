# Left movement selection after standard practice

[Method](protocol.json) · [Matched results](matched.json) · [All choices](summary.json) · [Source](../../scripts/experimental/tt927_left_exact.py)

Take all 36 TT925 left decisions and replay both joint movements under native physics with a cloned camera, live encoder feedback and the same timing memory at each onset. Require the original policy to reproduce its active commands and each branch to reproduce its own award and event digest on reissue. Each selector sees only the outcome of its own choice after deciding. Subsequent arrivals come from TT925. Totals measure individual decisions on a fixed stream.

At point index 5 leg 2, opposite motion changed the bounce one step after the decision. Both movements failed. Opponent contact and separation agreed exactly. Maximum absolute difference in position was 3.33e−16 m, in velocity 1.75e−13 m/s and in spin 1.40e−11 rad/s. Keep each update and exclude the unequal arrival from paired scores.

| Left memory | Legal on first six points | Legal on 35 identical arrivals |
|---|---:|---:|
| Continue from TT892 | 16 | 24 |
| Empty then learn | 17 | 26 |
| Freeze TT892 | 15 | 24 |
| Freeze TT872 | 16 | 25 |
| Learn only from wins | 17 | 26 |
| Learn only from faults | 14 | 23 |
| Always ordinary | 17 | 25 |
| Always specialist | 14 | 23 |

The best choice after seeing both awards could have earned 29. Six matched approaches defeated both movements. The online selector missed four chances to switch to the specialist and lost one shot by switching away from the ordinary stroke. Holding onto earlier knowledge did not pass the retention or learning advantage tests here. The one-shot difference between the two frozen memories alone gives little evidence of forgetting.

Use the committed TT926 first five points and run `python -m scripts.experimental.tt927_left_exact run`. The loader checks all cases and records. The [initial audit](../tt927_left_audit/README.md) was interrupted before any new records were written.
