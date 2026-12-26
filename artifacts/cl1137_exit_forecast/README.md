# CL1137 · Read the early trajectory and predict later drift

[Protocol](PROTOCOL.md) · [Streaming replay](../../scripts/continual/exit_forecast.py) · [Analysis](../../scripts/continual/exit_forecast_score.py) · [Results](results.json)

Run `python -m scripts.continual.exit_forecast` to replay the eight published Desk 65 activations from real-bouncing at aa3cc1be. An optional CSV path accepts the same format. Standard library only. It shows how many lessons were available, when the first velocity forecast was made, the later observed relative drift and when the lesson arrived. The tool sends no commands. Positive means rightward in the image. Scale is held ball radii per 100 ms. A camera minimum cannot establish physical contact.

All eight showed positive relative drift after the second visible low. Across the last seven, the median advance notice to that low was 128 ms. The same flight's early velocity had .376 mean absolute error. Correcting by the first residual gave .461, updating the residual .418, fitting a slope and intercept .419, and using the running outcome mean .512. The seven drops come from one previously studied recording. The tool has no information about missed releases outside the log.

| Later simulated offers | Scored | Early velocity | Prior outcome mean | Updating residual | Linear fit |
|---|---:|---:|---:|---:|---:|
| CL1094 | 28 | .200 | .382 | .443 | .363 |
| CL1096 | 22 | .336 | .192 | .375 | .247 |
| CL1124 | 17 | .197 | .309 | .439 | .318 |
| CL1128 | 22 | .275 | .313 | .516 | .343 |
| CL1136 | 16 | .242 | .316 | .440 | .275 |

Here the target is physical exit velocity divided by .2 m/s. The optical outcome can favor different predictors. For CL1136, prior mean gave .154 error against optical feedback but .316 against motion. Earlier observations help on CL1096 with strong repeatable drift. No consistent gain across setups. No scored physical exits lacked the optical outcome. See [CL1138](../cl1138_exit_frame/README.md) for why the measurements disagree.

Run `python -m scripts.continual.exit_forecast_score` to reproduce the analysis. Python CPU 2.58 s.
