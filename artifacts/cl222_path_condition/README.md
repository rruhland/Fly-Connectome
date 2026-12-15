# CL222 · Adapting joint paths to a new arrival

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/path_condition.py) · [Trials](../../scripts/continual/path_trials.py) · [Scoring](../../scripts/continual/path_score.py) · [Results](results.json)

Build a bank of 248 successful paths from the eleven practice actions on 77 of 103 earlier earned arrivals. For each of 52 later inputs pick four different source arrivals. Replay the joint reference path from the actual reference at the first credited incoming cue. Retime by the difference in expected contact times. To move the strike, approximate how contact position and face normal change with five joint angles and timing. Condition the joint and time change on the desired ball displacement and altered incoming velocity. Limit every joint command. The covariance either uses fixed scales or shrinks a local covariance toward them. This is a local application of [Gaussian conditioning](https://github.com/dfki-ric/movement_primitives/blob/main/movement_primitives/promp.py#L110-L162) inspired by [Paraschos et al.](https://papers.nips.cc/paper/2013/file/e53a0a2978c28872a4505bdb51db06dc-Paper.pdf).

**All rows except the final row below use a teacher's future measurement of the new incoming ball**, extrapolated to the source strike plane. Keep them out of live control. Only the final row uses a public forecast from the new input. Teacher measurements from earlier practice are allowed in the bank.

| Proposal | First legal A / B | Any of four legal A / B | Any stable A / B | Contact → forward → legal across 208 attempts |
|---|---:|---:|---:|---:|
| Replay | 10 / 9 | 17 / 17 | 15 / 16 | 139 → 117 → 76 |
| Time only | 13 / 15 | 18 / 20 | 15 / 16 | 143 → 121 → 95 |
| Local regression | 14 / 14 | 18 / 20 | 16 / 18 | 170 → 151 → 113 |
| Fixed covariance | 15 / 17 | 18 / 24 | 18 / 21 | 180 → 163 → 124 |
| Learned covariance | 15 / 18 | 18 / 23 | 17 / 21 | 180 → 163 → 128 |
| Learned with early optical estimate | 1 / 4 | 6 / 11 | 5 / 7 | 143 → 110 → 35 |

Stable means a nominal award and two more at ±1 mm. The original menu offered a legal movement on 19/23 and 26/29, stable on 16 and 21. CL161 actually selected 12 and 19 legal with 9 and 14 stable. The learned teacher's first choice gained four and lost one on A, gained four and lost five on B. Fixed and learned added four and three possible stable cases beyond the menu, but neither beat timing-only coverage in A. The optical rule found two and three possible new stable cases versus CL161 while losing most prior wins. The stored public flag counts gross additions only. Stop the comparison of motion variants. Check the early clock in [CL223](../cl223_arrival_clock/README.md).

Run `python -m scripts.continual.path_trials` for missing shards and `python -m scripts.continual.path_score` to verify from this directory's repository root with the CL161 environment. 2,702 branches, 109.68 worker CPU seconds. No new starts.
