# CL575 · Steering alone after a passive impact

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/free_steering.py) · [Verifier](../../scripts/continual/free_steering_score.py) · [Evidence](results.json) · [Tests](../../tests/test_effect_resolution.py)

Remove the normal drive entirely. Keep the learned lateral response and the reference and tracking channels. Joint coupling can still move the blade vertically. All controllers start at the same supplied posture and share the first native contact, before a public optical reversal lets the movement policy see the ball. The roll survey and encounter clock remain.

| Flights in six seconds | High − | High + | Shifted − | Shifted + | Total |
|---|---:|---:|---:|---:|---:|
| Steer only | 5 | 4 | 5 | 6 | 20 |
| Steer with empty inverse | 5 | 5 | 6 | 5 | 21 |
| CL569 stationary | 3 | 2 | 2 | 3 | 10 |
| CL569 with speed maintenance | 9 | 15 | 13 | 16 | 53 |

Steering exceeded stationary on every release but retained only 38% of the CL569 count. All four practiced trials ended on the rim or underside at 2.55, 4.20, 3.57 and 2.52 seconds. Practice helped survival descriptively compared to the empty inverse on all four but added no overall flights. Keep this component control. Avoid inferring how much of the steering effect depends on table learning without its own ablation.

Use CL524 settings and run `python -m scripts.continual.native_batch free_steering 0 1 2 3` then `python -m scripts.continual.free_steering_score`. Reported CPU seconds were 151.26.
