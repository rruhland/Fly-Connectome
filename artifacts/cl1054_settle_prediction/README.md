# CL1054 · A quiet joint reading can hide a vibrating paddle

[Protocol](PROTOCOL.md) · [Prediction and replay](../../scripts/continual/settle_prediction.py) · [Results](results.json)

Predict the coming 100 ms of movement given that the current command is held. Fit each pitch joint's response to the last eight reference changes from the initial empty preparation. Apply the existing height conversion to encoder motion and projected motion. Add the relative blade vibration inferred from the startup camera, including motion from before the last write. Compare the larger of projected travel in mm and peak speed divided by 50 mm/s to half the evaluator limit. Check again every 33 ms up to 400 ms. Count timeouts separately and score the final window even on timeouts.

| Estimate | CL1029 flags / 52 | Mean additional ms | CL1052 flags / 44 | Mean additional ms |
|---|---:|---:|---:|---:|
| Immediately or joints alone | 4 | 0 | 3 | 0 |
| Blanket two-tick delay | 3 | 67 | 2 | 67 |
| Other setup response | 4 | 39 | 2 | 12 |
| Own startup response | 0 | 44 | 1 | 25 |

**The indicator fails the readiness test.** On 102927 and 102928 it never declared quiet within 400 ms. On 105206 it did so after one tick, forecasting .47 against actual travel of 1.29 mm. No raw encoder-only warning fired. Own initial risk ranked flagged movements above nonflagged ones in 93.75% and 98.37% of comparisons. Only seven total positive cases. Random assignment of the same waits within each panel would leave 3.46 and 2.70 flags in expectation.

Reissued every original observation history using the unchanged actions. Matched all 96 first windows against archived travel to within 0.0000001 mm. Only assessment time changes in this diagnostic, while stationary commands continue. The 100 ms check does not characterize later oscillations. Both panels include held controls. No automatic permission or physical conclusion. See [CL1055](../cl1055_play_settling/README.md) for what previous strokes teach the predictor.

Run `python -m scripts.continual.settle_prediction`. Completed Python work 86.46 CPU seconds, excluding child Node processes.
