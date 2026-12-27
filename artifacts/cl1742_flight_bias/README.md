# CL1742 · Was the sideways error only a consequence of this release?

**Keep the existing drift update.** Removing a learned contribution from the incoming flight made the estimate of a persistent bias less useful on the second panel. Even the best fit on that panel came from seeing the current fall alone. Neither panel supports switching to the combined predictor.

[Plan](PROTOCOL.md) · [Predictor](../../scripts/continual/flight_bias.py) · [Measurements](results.json) · [Tests](../../tests/test_flight_bias.py) · [Separate causes in simulation](../cl1743_flight_factors/README.md)

Slope 0.412 from 44 observed practice pairs. Within each CL1725 setup and intervention, remove the mean incoming and outgoing speeds. Regress the latter on the former with one shared scalar and a ridge. For the test panels use the original player's fixed public observations. Predict the next observed drift before updating. Each completed drop contributes its own observation, including failures if visible. Move the estimate using the [CL1726](../cl1726_adaptive_level/README.md) clipped running average. Since the original commands have zero added calibration, the inferred correction is calculated in that fixed reference.

| Input | Earlier first 4 | Earlier later 20 | Mixed first 4 | Mixed later 20 |
|---|---:|---:|---:|---:|
| Predict zero | 79.45 | 53.38 | 20.81 | 65.25 |
| Retain observed drift | 79.45 | 33.96 | 20.81 | 62.98 |
| Retain residual after fall correction | 79.45 | 33.77 | 20.81 | 65.91 |
| Current fall only | 66.02 | 53.71 | 39.00 | 59.41 |
| Residual history and current fall | 66.02 | 35.84 | 39.00 | 62.50 |
| Full history and current fall | 66.02 | 38.13 | 39.00 | 59.57 |
| Opposite attribution and prediction | 92.88 | 37.09 | 22.62 | 63.69 |

Numbers are mean absolute errors in mm/s. Each setup contributes five later drops. The small residual-history improvement on the earlier panel reversed when excluding setup one or three. On the newer panel the original drift history helped on two setups while hurting on two.

**Timing matters.** Incoming speed is a line fit on marks showing downward motion until the observed height first falls below 55% of its held value or the descent ceases. Only three of 24 final marks on each panel arrived before physical contact one. Median delivery was 37 and 24 ms after contact respectively. Some detections can span the reversal, and ending the fit at a direction change can require the following observation. This analysis concerns later measurements and the next preparation. It gives no evidence of anticipation prior to first contact, improved bounce scores or physical accuracy.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with CL1725, CL1726 and CL1737 data present and generated file absent. CPU 1.58 s.

```sh
.venv/bin/python -m scripts.continual.flight_bias
.venv/bin/python -m pytest -q tests/test_flight_bias.py
```
