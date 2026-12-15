# CL177 · Delaying the strike decision tied early commitment

[Plan](PROTOCOL.md) · [Learning rule](../../scripts/continual/delayed_strike.py) · [Score](../../scripts/continual/delayed_strike_score.py) · [Results](results.json)

Choose one of three preparations, observe how the arm moved and how the ball estimate changed, then choose one of three strikes. During practice each preparation received credit for the nominal result of a strike chosen with its own launch withheld from training. The 103 practice inputs and both test panels use archived native branches. No grader features entered a decision.

| Policy | Legal of 23 / 29 | Legal also at ±1 mm |
|---|---|---|
| CL151 | 11 / 18 | 9 / 13 |
| CL155 frozen | 16 / 17 | 12 / 14 |
| Matched early commitment | 14 / 18 | 11 / 14 |
| Delayed strike | 14 / 18 | 11 / 14 |
| Hindsight given delayed preparation | 17 / 22 | 13 / 20 |
| Hindsight over all nine | 19 / 25 | 16 / 20 |

Even given the same preparation, removing body readings changed only one and four strike decisions. Removing optical revisions changed one and three. With the full preparation held fixed, dropping the body readings raised the second panel to 20 legal and 16 stable, with no such effect on the first. These observations give little reason to deploy an online version of this estimator. The hindsight rows maximize each metric separately and are unavailable to the player.

Run `python -m scripts.continual.delayed_strike_score` to retrain and rescore in about .08 CPU seconds after loading. This experiment was proposed in independent review.
