# CL1717 · Nonlinear forecasts improved every recorded movement, but Desk alone still won

**Keep the Desk-only predictor as the reference.** Giving each retrieved memory its own nonlinear predictor lowered mean error on all 18 recorded Desk movements relative to the linear router. Error fell from 1.1635 to .9029 encoder counts. The same nonlinear predictor learning only from Desk reached .8385 and won 14 of 18 comparisons. Earlier simulated experience helped on the first Desk activation. Neither the three-return retrieval test nor the transfer test passed.

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/nonlinear_recall.py) · [Replay](../../scripts/continual/nonlinear_recall_trials.py) · [Scoring](../../scripts/continual/nonlinear_recall_score.py) · [Trials](trials.json.gz) · [Results](results.json) · [Tests](../../tests/test_nonlinear_recall.py) · [Hashes](files.sha256)

## What the observer can use

Replay [CL1716](../cl1716_recorded_reentry/PROTOCOL.md)'s exact 270-movement stream. Each of four blocks contains the corresponding quarter of 48 native table launches, six CL1709 simulated bounce movements and then part of the public [Desk 65 pitch record](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv). Recorded activations 41–58 remain in order. Use only movement boundaries, issued pitch changes and encoder responses relative to the starting pose. The main observer sees no source or task identifier. Every prediction precedes its target read. This is a retrospective prediction study with fixed movements. It cannot establish a gain in actual control, safety or physical returns.

Keep [CL1711](../cl1711_predictive_switch/README.md)'s linear assignment probabilities. Each memory now also contains the unmodified [CL1313](../cl1313_servo_state/README.md) learner. That learner weights five predictions separately by joint, including position and movement neighbor lookups in its most recent 512 examples. Temporary copies update at every receipt. The next prediction averages their adaptive outputs using the current routing probabilities. Only the selected memory keeps its updates at the boundary. An inactive memory stays unchanged. The final read completes the last real write. Any prediction at that terminal read is discarded. The same models and updates apply to all three sources.

Verified all CL1716 linear predictions, final weights and chosen memory identities. The isolated Desk control reproduces every CL1313 comparison in CL1716. The initial replay integrated the Desk increments back to positions and failed this check at activation 50. Differences near machine precision changed a neighbor tie. The published run preserves the original recorded writes and verifies their exact differences. Simulated streams supply increments, integrated from zero.

## First exposure and returns

Mean absolute error in encoder counts. Average axes and intervals within one movement first, then movements. Each entry gives **first interval / first five / whole movement**. The first recorded activation follows substantial simulation history. The isolated control starts at the common prior.

| Desk activation | Routed nonlinear | Dormant memories hidden | Desk only | Desk only, routed | CL1716 linear, whole |
|---|---:|---:|---:|---:|---:|
| 41 | 0.8837 / 2.3892 / 1.0885 | 1.3114 / 2.4724 / 1.1126 | 0.5440 / 2.5157 / 1.1652 | 0.5440 / 2.5157 / 1.1652 | 1.1725 |
| 46 | 0.1771 / 0.7021 / 0.7456 | 0.2657 / 0.7370 / 0.7452 | 0.0820 / 0.4581 / 0.6044 | 0.0839 / 0.4534 / 0.6032 | 0.9965 |
| 51 | 0.8356 / 2.0594 / 0.9704 | 0.7284 / 2.1433 / 1.2587 | 0.0346 / 1.3986 / 0.8760 | 0.0623 / 1.3961 / 0.8756 | 1.0895 |
| 55 | 1.1352 / 1.7670 / 1.2175 | 1.0178 / 2.1695 / 1.7559 | 0.0569 / 1.2143 / 1.0941 | 0.0727 / 1.2115 / 1.0933 | 1.4697 |

The first Desk movement used the memory previously selected on simulated bounces. It improved from 1.1652 counts with no Desk history to 1.0885 with routing, but its first interval worsened from .5440 to .8837. The same memory won activation 42. A different memory won all 16 remaining Desk movements.

Hide dormant candidates only on the indicated movement and keep the latest winner plus a fresh predictor. Discard these comparison updates. On the three returns, full access improved 51 and 55 but worsened 46 by about .0004 counts. The average fell from 1.2533 masked to .9778 with retrieval. All three returns were worse than both isolated nonlinear controls. Removing any one block from scoring still favored Desk alone by .047–.077 counts. The fixed history is retained during these omissions.

## What each source gained and lost

Whole-movement errors. Parentheses give how many of the combined routed nonlinear model's errors improved / worsened relative to that row. Ties within 10⁻⁹ count are omitted. Separate controls receive source labels. A pooled model keeps one shared CL1313 history. A fresh model learns only within each movement.

| Model | Table / 228 | Simulated bounce / 24 | Recorded Desk / 18 |
|---|---:|---:|---:|
| Routed nonlinear | .5178 | .3836 | .9029 |
| CL1716 linear router | .6359 (178 / 50) | .4354 (22 / 2) | 1.1635 (18 / 0) |
| Pooled nonlinear | .5579 (166 / 61) | .6123 (22 / 2) | 1.1742 (17 / 1) |
| One nonlinear per source | .4875 (15 / 212) | .4667 (18 / 6) | .8385 (4 / 14) |
| Separate nonlinear routers | .5169 (34 / 157) | .3648 (6 / 18) | .8398 (4 / 14) |
| Fresh nonlinear | 2.5818 (227 / 0) | .4413 (16 / 8) | 1.2475 (18 / 0) |

On Desk the combined router's mean first-interval error was .3577 versus .2688 for the linear router and .0826 for Desk alone. For the first five intervals the same comparison was .9681, 1.3084 and .8072. The nonlinear prediction improved on the linear model after the earliest interval. Separate nonlinear routers had lower overall error on every source.

| Later recordings | Routed nonlinear | Desk only | Desk only, routed | Pooled nonlinear | CL1716 linear |
|---|---:|---:|---:|---:|---:|
| 51–58 | .8227 | .7959 | .7976 | 1.0976 | 1.0408 |
| Seven excluding 56 | .8000 | .7710 | .7726 | 1.0695 | 1.0312 |
| 56 alone | .9819 | .9705 | .9725 | 1.2945 | 1.1074 |

## Timing

[Wall-clock repeat](../../scripts/continual/nonlinear_recall_clock.py) · [Timings](clock.json)

One CPU. Prediction generation took 40.3 CPU seconds including imports and all arms. Across the 6,126 intervals, the combined router used 18.62 CPU seconds in its movement calls versus 3.79 pooled. This includes preparing copies and committing the final state. Timer readings clustered around four ms increments. Repeat both paths with a monotonic wall clock, requiring identical errors, including model copies in the first prediction and recording terminal processing separately. Exclude loading and evaluation. This repeat took 26.2 CPU seconds. Scoring took 1.1 CPU seconds. An earlier run stopped at the failed Desk check after 19.8 CPU seconds.

| Elapsed per prediction | Median ms | 99th ms | Maximum ms | Above 33⅓ ms |
|---|---:|---:|---:|---:|
| Combined, all intervals | 2.71 | 9.58 | 247.02 | 17 / 6,126 |
| Pooled, all intervals | .52 | 2.19 | 37.66 | 1 / 6,126 |
| Combined, Desk intervals | 3.07 | 6.62 | 7.41 | 0 / 395 |
| Pooled, Desk intervals | .54 | 1.50 | 2.83 | 0 / 395 |

Maximum terminal processing was 15.99 ms combined, 3.18 ms pooled. Elapsed times include host scheduling variability. No image acquisition, rendering, control or motor communication ran during prediction. There is no real-time guarantee.

## Reproduction

Use the existing repository environment and public Git object referenced above. Generation requires a clean output directory containing PROTOCOL.md. Tests and hashes run on the published archive.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 3 .venv/bin/python -m scripts.continual.nonlinear_recall_trials
taskset -c 3 .venv/bin/python -m scripts.continual.nonlinear_recall_score
taskset -c 3 .venv/bin/python -m scripts.continual.nonlinear_recall_clock
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_nonlinear_recall.py
sha256sum -c artifacts/cl1717_nonlinear_recall/files.sha256
```
