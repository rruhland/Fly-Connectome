# CL942 · Practiced timing transferred, further reward updates changed little

[Protocol](PROTOCOL.md) · [Model and scoring](../../scripts/continual/response_credit.py) · [Results](results.json) · [Tests](../../tests/test_response_credit.py)

Learn the value of acting one, two or three ticks ahead, or leaving the stroke alone. On 103 practice histories CL235 supplies two movement models from ordinary and reduced drives. During the first six common commands compare one-step predictions with observed travel under two possible delivery delays. Project the observations onto the line between the predictions, choosing the delay with the smaller residual. Use these fractional weights to learn action-specific legal rates from the 62 CL234 histories, four simulated settings each. A half-win and half-loss initialize each estimate. The training settings are supplied for fitting the movement predictors. Only commands and encoder evidence identify the current response in the player.

On CL236 use only the selected nominal award to update after each choice. Each body gets a separate stream of 52 inputs on 27 different launches. All four choices have the same control and measured prefix. Each panel includes ordinary and delayed stock plus a second strength with and without delay. The two panels share the stock data. Stability requires legal returns at nominal and ±1 mm. CL236 originally inspected these branches with different decision rules.

| Decision | 70% panel legal / stable | 80% panel legal / stable |
|---|---:|---:|
| No change | 69 / 50 | 79 / 59 |
| Always one tick ahead | 80 / 56 | 91 / 66 |
| Always two | 80 / 55 | 83 / 62 |
| Always three | 70 / 53 | 72 / 55 |
| CL235 rule | 85 / 64 | 90 / 72 |
| Scrambled payoffs | 84 / 63 | 87 / 63 |
| Online without prior rewards | 80 / 57 | 85 / 66 |
| Practiced and fixed | 90 / 66 | 96 / 74 |
| Practiced and reset each launch | 90 / 66 | 96 / 74 |
| Practiced and updating | 90 / 66 | 96 / 74 |

Against CL235 on the 80% panel, five of the six additional returns came from delayed stock and one from delayed 80%. All 52 delayed stock movements chose a one-tick advance. This is weak evidence of transfer specifically to new strength. Updating changed only one choice across the shifted panel versus fixed, with identical totals. The output changes speed abruptly. [CL943](../cl943_timing_transfer/README.md) tests a smoother decoder and the more recent motor.

Run `python -m scripts.continual.response_credit`. Recorded CPU .64 s using existing native outcomes.
