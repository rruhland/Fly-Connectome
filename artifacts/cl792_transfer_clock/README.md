# CL792 · A timing lesson transferred across rigs when the rebound law matched

[Protocol](PROTOCOL.md) · [Evaluator](../../scripts/continual/transfer_clock.py) · [Scores and pairings](results.json)

**There is a reusable timing signal. The evaluator supplied the match.** Take each [CL789](../cl789_repeated_ball/README.md) original controller's first public optical lesson on each of the two laws. Apply each of these eight frozen discrepancies to each [CL791](../cl791_ball_replication/README.md) original provisional deadline. Use the exact same original contact time throughout. Every recipient had an opening and a second collision. No new movement or training.

| Recipient | Mean absolute error, ms, no correction | Actual previous lesson | Sign × 1/30 s | Matching law and rig | Matching law across other rigs | Other law, same rig |
|---|---:|---:|---:|---:|---:|---:|
| All 72 | 26.14 | 21.29 | 23.30 | 7.36 | 11.01 | 52.37 |
| .70 | 30.98 | 20.41 | 23.97 | 7.66 | 11.25 | 48.82 |
| .84 | 21.31 | 22.16 | 22.63 | 7.07 | 10.77 | 55.92 |
| Rolled | 25.88 | 24.55 | 20.75 | 10.56 | 14.48 | 52.10 |
| Slow | 26.41 | 18.02 | 25.85 | 4.16 | 7.54 | 52.64 |
| 48 repeats | 26.44 | 10.33 | 11.06 | 7.04 | 10.75 | 52.66 |
| 16 changes | 25.45 | 51.91 | 58.78 | 7.72 | 11.42 | 51.68 |
| Eight first drops | 25.79 | 25.79 | 25.79 | 8.61 | 11.77 | 52.01 |

Average the three other rigs' absolute errors for each recipient. The registered 20% screen passed with a 58% reduction. Even after removing the most favorable whole history the improvement was 13.86 ms. Mean error when changing actuator order and blade together was 7.27 ms. Changing the camera and either other factor gave 12.88 ms in both cases. On the same law and rig the largest absolute error was 20.56 ms. On the same rig with opposite law it was 69.79 ms. In actual carry, 28/72 forecasts were late and the worst absolute error reached 72.30 ms. A single interval with the previous lesson's sign came within .73 ms of actual on repeats and should remain a simple comparator.

These rigs bundle two changes at a time. They cannot isolate camera, tool and actuator effects individually. The same ball model varies restitution from first contact while the two views share assumed geometry. The discrepancy may also capture optical bias or modeling error. There is no observation of a hidden change before it affects the public stream. Early selection of a memory by the learner, useful behavior after a change, generalization to a different task and physical transfer are all unverified. About .73 Python CPU seconds.

```sh
python -m scripts.continual.transfer_clock
python -m pytest -q tests/test_transfer_clock.py
```
