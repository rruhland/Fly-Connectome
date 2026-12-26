# CL1586 · Correcting for the moving paddle helped on Desk and hurt in simulation

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/moving_low.py) · [Reader](../../scripts/continual/moving_low_score.py) · [Intervals and pins](results.json.gz) · [Tests](../../tests/test_moving_low.py) · [Motion follow-up](../cl1590_matched_opening/README.md)

**Keep the estimator offline.** Using the first rising observation and available encoder history beat a frozen simulation-trained position estimate on all eight recorded [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) activations. The direct motion comparison was smaller. The moving-face estimate beat the same method with a stationary paddle on six, losing two. The total advantage was 52 ms, 37 after dropping the largest gain. On both CL1546 exposure clocks a stationary assumption did better, as did reversing the sign of arm motion. Changing the method also changed the rebound prior and time model. The large difference against position alone cannot be credited to motion correction.

## First rise, same information deadline

Each cell gives mean absolute error in ms predicting the interval between two apparent side-image lows. Use the [CL1578](../cl1578_rise_size/README.md) common decision and label set. No additional exclusions. The final column is the full method with a running residual correction. The clocks repeat the same launches. No observed interval proves a physical contact.

| Panel | Scored / offers | Full | Stationary | Reversed | Equal height | Host stamps | Frozen position | Updated full |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Desk 65 | 8 / 8 | 36.3 | 42.8 | 43.5 | 40.5 | 41.3 | 90.5 | 40.3 |
| CL1546 even | 11 / 16 | 51.1 | 44.7 | 44.6 | 63.5 | 54.2 | 37.2 | 30.7 |
| CL1546 stamp-locked | 11 / 16 | 53.1 | 48.7 | 46.6 | 60.4 | 60.8 | 34.8 | 51.5 |
| CL1410 | 21 / 32 | 43.3 | 39.7 | 38.8 | 52.5 | 40.9 | 36.2 | 34.2 |
| CL1570 | 16 / 24 | 64.7 | 58.5 | 53.7 | 73.2 | 64.6 | 21.9 | 39.6 |

The full estimate averaged 20 ms late on Desk and 51 ms early on CL1546 even. It underestimated **every** readable interval there. The later [opening check](../cl1590_matched_opening/README.md) found the sign difference persisted among optically similar trajectories but no pair with similar encoder motion. This keeps sensor, release, actuation and prior differences confounded. On the first recording the full estimate was 237 vs 192 ms observed. Two-mark ballistics gave 207. On 57 the estimate missed by 91 ms. Updating made later Desk forecasts worse, 35.1 → 39.7 ms vs 29.2 for updated position and 55.2 cold. Wrong-sign updates gave 34.8. On later CL1546 even, updating helped 53.5 → 25.5 but on locked it gave 53.2 vs 42.5 updated position. Neither credit screen passed.

As a separate check, shift the predicted image stamp back 40 ms and compare with the actual second contact in simulation wherever available, including one additional locked case without a camera label. Full / updated errors were 39.7 / 23.3 ms even, 42.5 / 45.8 locked, 36.6 / 28.5 CL1410 and 53.7 / 31.2 CL1570. Of the readable pair windows above, only six even and seven locked left 100 ms. The same timing assumption leaves five on Desk. No control change or physical speed claim.

## Method and verification

Fit a continuous two-arc path across a candidate reversal using the [CL1522](../cl1522_desk_energy/README.md) geometry. Remove available encoder displacement and express velocity relative to the local moving face. Estimate incoming speed, outgoing speed and clearance jointly with Gaussian regularization. Integrate out all three for a likelihood over 25 possible times within ±24 ms. At each time, compute the return to the last issued pitch target under gravity using conditional mean speed. Average those intervals with the likelihood weights. The latest command was unavailable during prediction. A fixed 40 ms exposure age, 33.28 ms spacing, .62 nominal response, 20 mm per radius and rigid tangent are assumptions. They can be wrong under both clocks.

Run from the project root with NumPy, the pinned public recording object and one numerical thread. Verification recomputes all records. Use `--record` only with the output absent. Generation took 1.24 CPU seconds, recomputation .97 and four tests 1.31. An initial synthetic check expected the true speed within a fixed tolerance after integrating across uncertain timing. That assumption was wrong. A direct calculation using the five-dimensional observation covariance now verifies the posterior independently. The first test run used another 1.29 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 3 .venv/bin/python -m scripts.continual.moving_low_score
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_moving_low.py
```
