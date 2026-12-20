# CL661 · Predicting motion from table images

[Protocol](PROTOCOL.md) · [Estimator and audit](../../scripts/continual/optical_motion.py) · [Fits and results](results.json) · [Tests](../../tests/test_optical_motion.py) · [Active test](../cl662_optical_exchange/README.md)

Using raw triangulations in TT37 development, predict position after one to fourteen more 30 Hz frames. For each history length and horizon, regress displacement on the secant of the recent positions, sharing a gain across coordinates with three distinct offsets. Downweight high residuals and exclude large second differences in training. Each fit used 169 to 2,956 overlapping examples. Only calibrated metric positions and timestamps enter this fit. It has no supplied acceleration, drag or impact examples labeled by the simulator. It assumes spatial translation invariance and regular sampling.

| History length | Held sequences | Two frames ahead, median error in mm | Constant displacement |
|---|---:|---:|---:|
| 3 | 1,404 | 8.41 | 46.25 |
| 4 | 1,362 | 9.01 | 57.01 |
| 5 | 1,320 | 11.81 | 67.98 |
| 6 | 1,279 | 18.88 | 78.82 |

Predict the first downward crossing of the paddle plane using only the first three paired positions from the [CL644 recordings](../cl644_early_pair/README.md) with a stationary paddle. Mean absolute timing error was 2.30 ms normally and 6.49 ms with the first detection pair omitted, versus 165.46 and 52.09 for constant displacement, and 5.55 and 8.42 for a gravity-based extrapolation. All eight had a forecast. These are four reused drops under two schedules, with duplicate forecasts across roll signs. Contacts entered scoring only. Passed the screen. Good timing alone says little about velocity accuracy.

Run `python -m scripts.continual.optical_motion`. Primary implementation and verification, 0.18 CPU seconds.
