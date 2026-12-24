# CL857 · Measured side-image availability changed 162 frame assignments

[Protocol](PROTOCOL.md) · [Receiver](../../scripts/continual/host_delivery.py) · [Assignments](calibration.json) · [Checks and replay](../../scripts/continual/host_delivery_score.py) · [Scores](results.json) · [Tests](../../tests/test_host_delivery.py)

**Use 4.81 ms as a fitted effective allowance for this simulated side stream.** It reproduced 89 of 91 post-activation host assignments on the second four public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) recordings. The old nine-ms rule reproduced 72. The change cost one run through fourth in closed-loop simulation. Retain the old timing for comparison.

## From a frame stamp to its consuming read

For every side frame consumed strictly after activation, look up the previous control read and the consuming read. If the consumer used the newest available batch, a constant allowance after the stamp must be larger than the first difference and no larger than the second. Choose the midpoint of the feasible range on activations 51–54. Earlier observations lack the required previous read. The entire set was examined during development.

| Activations | Samples | Range for agreement ms | Zero allowance | Nine ms | Fitted |
|---|---:|---|---:|---:|---:|
| 51–54 | 105 | (4.31, 5.31] | 92 | 93 | 105 |
| 55–58 | 91 | Incompatible (>4.72 and ≤4.53) | 83 | 72 | 89 |

The two missed assignments show that effective availability varies. A camera can expose well before its frame reaches the host. This fit concerns only batching after the host stamp. It does not measure processing time, transport delay, shutter midpoint or total image age. The recorded trials do not identify missing release triggers.

## Closed-loop comparison

Use [CL854](../cl854_response_recall/README.md) play including tilt adjustment and its own exposure-age estimate. Generate both schedules and verify exact agreement of all nine-ms trials with the existing histories. Wrist polling, sensor frame intervals, MJPG and optics remain unchanged. Compare 1,230 side timestamps common to the new and old receiver at the start of each corresponding trial. All match. The fitted receiver consumed 162 of these one control read sooner. The action feedback can then change subsequent images. Histories stop acquisition when the player expires. The 12 releases and six waits include 1,232 and 1,233 frames respectively across the original and fitted schedules.

| Measurement | Nine ms | Fitted |
|---|---:|---:|
| Median stamp to use, ms | 23.93 | 19.59 |
| Max stamp to use, ms | 42.25 | 38.05 |
| Empty / single / paired reads | 85 / 1128 / 52 | 73 / 1147 / 43 |
| Active second / pair / fourth | 9 / 9 / 6 | 9 / 9 / 5 |
| Active / near 16 cm | 35 / 10 | 33 / 10 |
| Measured jerk per speed | 585 | 594 |
| Turns per moving s | 14.90 | 15.17 |
| Median 500 ms post-expiry path ° | 1.214 | 1.668 |
| Median / worst excursion ° | .080 / .188 | .080 / .188 |
| Turns in five matched holds | 4 | 1 |

No gate time changed. Both missed 85402 and 85416. No early or held activations. Median permission, first command and actual motion occurred at 167, 200 and 283 ms. All ten activated releases changed commands. Only 85414 changed an early pair or fourth, losing the fourth. Both arms had five open at two seconds. No timing optimization or performance claim. Simulated acquisition and the hardware's wrist visibility still differ. This optional receiver leaves all standard and live code unchanged.

Use CL854 dependencies. Run `python -m scripts.continual.host_delivery`, `python -m scripts.continual.host_delivery_score` and `python -m pytest -q tests/test_host_delivery.py`. About 121.56 Python CPU seconds for generation and final verification, excluding Node and the initial checker failure on the historical nine-ms assumption.
