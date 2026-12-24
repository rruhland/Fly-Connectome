# CL770 · Earlier movements taught the arm to predict the next joint change

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/response_population.cjs) · [Evaluator](../../scripts/continual/response_population.py) · [Prior](prior.json) · [Results](results.json)

**Passed the simulation prediction screen.** Mean absolute error fell from .0757° starting fresh to .0450° over the first six active exchanges. Every release improved on average over the two tools. Removing the strongest release still saved .0289°. Continuing to update the population after each drop contributed only .00049° relative to starting from the table distribution each time. The [closed-loop comparison](../cl771_population_control/README.md) failed to show a reliable improvement in performance.

| Predictor | Early degrees | Projected vertical mm/s | Later active degrees | All degrees | Early on real logs ° | Real held / changed ° |
|---|---:|---:|---:|---:|---:|---:|
| Carry table distribution | .0450 | 14.16 | .0577 | .0359 | .1227 | .0839 / .1120 |
| Restart from table distribution | .0455 | 14.64 | .0582 | .0362 | .1281 | .0853 / .1151 |
| Fixed table mean | .0508 | 14.98 | .1047 | .0634 | .1350 | .0808 / .1295 |
| Isotropic uncertainty | .0485 | 14.56 | .0594 | .0372 | .1280 | .0877 / .1131 |
| Rotated axis priors | .0525 | 14.17 | .0632 | .0395 | .1411 | .0875 / .1218 |
| Cold then carry | .0466 | 12.87 | .0613 | .0385 | .1088 | .0818 / .1054 |
| Reset each drop | .0757 | 26.97 | .0660 | .0429 | .1609 | .0946 / .1260 |
| Predict no motion | .1148 | 46.24 | .2305 | .1400 | .2201 | .1014 / .1690 |

Each independent episode has equal weight. The projected velocity describes the nominal arm at Ready and excludes blade deflection. Cold then carry had the best projected speed estimate, and the rotation nearly matched carry on this quantity. First-drop early error was .0351° carry vs .0623° cold. On the six offers immediately following actuator order changes it was .0363° vs .0402° cold. On the eight with unchanged order cold was better, .0476° vs .0540°. These splits have different releases. No causal switch comparison.

## What carries across a restart

On each of the 32 [CL758](../cl758_table_tool/README.md) histories fit the eight-tap response to issued increments independently per joint with the same regularizer and prior as CL739. The same histories used old table commands translated into new simulated actuator and camera assemblies, without a ball. This is extra simulated motor experience. No desk bounce training. The new learner stores the mean and covariance of response coefficients. Within each history the covariance is the inverse regularized command Gram matrix times the assumed one-count noise variance. Total covariance includes variation of the individual fits around the running mean. At each new read a recursive least-squares update adjusts all lags in proportion to their joint uncertainty. Each offer also gets a separate fit under the original prior for updating the population once. Save only count, mean and scaled covariance for each axis. Hide actuator order and scene identity. No backpropagation.

The table comparison adapts within each offer but never changes its initial distribution. Fixed uses the prior mean without updating. Isotropic preserves the trace but drops cross-lag structure and differences in marginal variance. Rotation assigns each joint the next one's prior while keeping normal updates. Cold uses no source histories and starts carrying after the first offer. Reset has neither source nor cross-offer memory. Early means the first six predictions after any pitch command change remains in the eight-slot history. Compare before consuming each next read. Use the two original gradual [CL769](../cl769_reference_motion/README.md) streams and the same actions for every model.

## Real recordings

The eight [public Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) logs are a separate sequence. The learner assumes uniform exchanges. Held is per axis and includes the late readings after a target stops changing. Cold then carry beat the transferred population on the early metric and on both held and changed intervals. Fixed did better still when held. Training includes no R8 traces, but simulated response was fitted to earlier R7 data from this device. There is no hardware trial, independent robot, confirmed cause of jitter or evidence about altered physical actions.

About .49 Python CPU seconds excluding Node. Use the CL759 environment and pinned Git object.

```sh
python -m scripts.continual.response_population
python -m pytest -q tests/test_response_population.py
```
