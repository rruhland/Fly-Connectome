# CL363 · Low descending arrivals expose a gap after the opening shot

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/rally_losses.py) · [Per-offer evidence](results.json.gz)

The six players share one 24-start development roster. Compare CL349 center and frozen with four CL362 players. Opponent faults carry the score across replacement serves. The ordinal number counts the arm's offers in that streak. One failure per complete game. Each player changes the replies it earns. All trajectory projections here use native measurements after the game and never enter the learner.

| Offer in streak | CL349 legal / offered | No contact / contacted fault | CL362 legal / offered | No contact / contacted fault |
|---|---:|---:|---:|---:|
| Opening | 36/48 | 0 / 12 | 81/96 | 0 / 15 |
| Second or third | 45/62 | 11 / 6 | 76/130 | 24 / 30 |
| Fourth or later | 25/44 | 10 / 9 | 29/56 | 13 / 14 |

Project each incoming ball from physical separation with the table to the standard camera crossing at y = −1.53 m using CL223 free flight. A low case is below 1 m and descending at that plane, including extrapolation for earlier impacts. A wide case is at least .20 m from the midline there. Every offer had a projection.

| Projected arrival | CL349 legal / offered | CL362 legal / offered | CL362 no contact / contacted fault |
|---|---:|---:|---:|
| Low only | 0/5 | 1/15 | 12 / 2 |
| Low and wide | 4/14 | 5/23 | 11 / 7 |
| Wide only | 44/56 | 65/102 | 9 / 28 |
| Neither | 58/79 | 115/142 | 5 / 22 |

**Opening and later failures differ.** Every opening made contact. None was in the low band. On later offers CL362 returned 6 of 38 low balls and 99 of 148 others. The low group accounted for 23 of 37 complete misses on later offers. Meanwhile, 28 wide-only shots and 22 shots in neither band made contact but still failed across all offers. Fixing low access alone cannot qualify the player.

**Shot variation matters for evaluation.** CL213 defines a multi-axis change by at least two of the lateral, depth, pace, angle and rise thresholds. Spin changes are recorded separately. After two consecutive such changes, CL349 returned 19/40 vs 51/66 on the other opponent replies. CL362 returned 34/69 vs 70/116. One CL362 replacement serve is in the ordinal counts and outside those reply counts. The shot distribution is different. For example, for wide-only CL362 replies both rates were 57% (20/35 and 24/42). Neither comparison isolates a causal cost of speed of variation. The sample repeats initial cards and subsequent trajectories can overlap. It cannot prove a shot is unreachable or support a confidence claim based on independent starts.

Reproduce with `python -m scripts.continual.rally_losses` in the CL161 environment. CPU .55 seconds. [Tests](../../tests/test_live_credit.py)
