# CL213 · What the fast opponent actually sent

[Plan](PROTOCOL.md) · [Audit](../../scripts/continual/delivery_audit.py) · [Record](results.json) · [Reach comparison](../cl214_stand_screen/README.md)

The opponent made **212 replies to 213 legal arm returns** (99.53%) across 144 distinct assigned starts. This is historical evidence for the reply target. These are different developmental cohorts with short streaks, conditional on the shots the arm could produce. The arm earned only 94 returns from those 212 replies. The rate and distribution could change markedly in long games.

| Source | Starts | Replies / opportunities | Arm returns on replies | Multiple changes | Consecutive multiple changes |
|---|---:|---:|---:|---:|---:|
| CL139 and CL143 ordinary stock | 80 | 103 / 104 | 40 | 66 | 22 |
| CL152 stock | 32 | 52 / 52 | 25 | 29 | 11 |
| CL163 stock including prepared arc | 32 | 57 / 57 | 29 | 39 | 14 |
| CL152 central on the same assignments | 32 | 61 / 62 | 34 | 38 | 18 |
| CL163 pan on the same assignments | 32 | 65 / 65 | 37 | 47 | 22 |

The last two rows are paired alternatives. All three primary cohorts had median one. Their immediate losses were 17, 5 and 4 respectively. No online updates here. Each game ended on arm fault. Nine unplayable feeds earned zero. A missed response in the start assigned to 4493 preserved one, then the arm returned the next serve and earned two total. Each point starts a new change sequence.

## Measured from the ball

Using TT1544's thresholds on successive legal arrivals in a point, 134/212 changed on at least two axes and 47/94 eligible transitions did so twice running. The arm returned 52/134 and 16/47 respectively. Spin changes of at least 20 rad/s in vector distance occurred 111 times and the arm returned 46. Spin is measured separately.

| Axis | Actual range | Change threshold | Returns / changed |
|---|---:|---:|---:|
| Lateral bounce | −.389 to .479 m | .24 m | 42 / 106 |
| Bounce depth | .310 to 1.292 m | .25 m | 71 / 133 |
| Forward pace after bounce | 2.28 to 5.35 m/s | .90 m/s | 34 / 98 |
| Horizontal direction | −20.63° to 20.23° | 15° | 17 / 39 |
| Upward speed after bounce | 1.59 to 3.63 m/s | 1 m/s | 7 / 43 |

These ranges do not establish full reachable coverage or human equivalence. High public forecasts (≥1.10 m) earned 28/106 against 66/106 lower. Actual deep bounces (≥1.10 m) earned 46/51.

## Fallbacks and reach

209 used the main switch path. Two wide defenses and one TT467 repair all had contact checks. The previously unaccounted launch 12087 leg 7 had its check in wide_defense.proof and the arm returned it. Its predicted bounce missed the recorded location by less than 3 nanometers. Across all 212, maximum disagreement was .0491 mm in bounce location, .000101 m/s in departure velocity and .0277 rad/s in departure spin. The logged family was regular on 117, arc on 44, depth on 49 and absent on two. Five previews lacked an explicit family including the three defenses. Four low alternatives were selected and the arm returned one. Treat requested shapes and measured changes separately.

On the first 155 replies we matched CL200 by launch, leg and the six public onset features. Its eleven movements covered 122 nominally and 103 at nominal and both ±1 mm height shifts. TT256 had 70/71 nominal and 64/71 stable, TT273 had 47/66 and 37/66, TT261 had 5/18 and 2/18. The stock player paid only 1/18 on TT261. All 212 had some historical reach evidence, which says little about these differences.

Run `python -m scripts.continual.delivery_audit` with PYTHONPATH=.:src and the CL161 environment. CPU 5.92 s. In the record, summary triples are count, touches, legal returns. Coverage rows give count, live returns, any tested contact, any tested legal and any tested stable.
