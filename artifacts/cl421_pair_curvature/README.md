# CL421 · A learned reward model ranked movements but did not improve the controller

[Design](PROTOCOL.md) · [Model](../../scripts/continual/pair_curvature.py) · [Screen](../../scripts/continual/pair_curvature_score.py) · [Prediction results](results.json) · [Native design](NATIVE.md) · [Policy](../../scripts/continual/curvature_policy.py) · [Trials](../../scripts/continual/curvature_trials.py) · [Audit](../../scripts/continual/curvature_score.py) · [Physical results](native.json) · [Tests](../../tests/test_pair_curvature.py)

Independent reviewer acquisition_contrast found paired physical alternatives in CL419 and suggested fitting a quadratic objective to reward differences and compiling it into a policy. Primary implemented both stages. Use the eleven alternative motions including the baseline on each approach. The task here rewards any legal placement. The baseline retrieves movements from winning demonstrations at the original sign. No privileged goal or simulator feedback in the policy.

Measure changes in rounded joint readings at cycles 6, 12 and 18. Every impact followed those readings. Learn three whitened movement axes, then a decoder to the first 18 issued command changes. For each input center the reward and features across attempts. This fits pair differences while preserving ties. Reward depends on linear terms in the movement coordinates modulated by the forecast and sign, with shared quadratic terms. Fit on the other panel and test on different launches. Ranking uses the observed movement of the held attempts and averages over all success vs fault pairs per input, then over inputs with both.

| Held inputs with both outcomes | Decoder energy explained | Quadratic | Linear | Constant slope | Broken reward |
|---|---:|---:|---:|---:|---:|
| A, 39 of 81 | 76.4% | 62.6% | 59.8% | 59.8% | 48.1% |
| B, 30 of 55 | 78.4% | 65.6% | 67.5% | 61.8% | 51.3% |
| Pooled | | 63.9% | 63.1% | 60.7% | 49.5% |

The screen passed narrowly. For physical action, project the fitted cost curvature to positive semidefinite, regularize and solve once during training. At execution a matrix maps public context into an offset in the measured movement basis. Clip its norm at two and decode into rates. No candidate evaluation or held encoder input. Measure legal / stable counts with the CL419 quantized reference interface. The scorer rebuilt practice, actions and all original outcomes.

| Controller | A | B | Saves / losses |
|---|---:|---:|---:|
| Unchanged | 44 / 36 | 34 / 29 | 0 / 0 |
| Quadratic | 42 / 35 | 36 / 26 | 3 / 3 |
| Linear | 46 / 35 | 34 / 26 | 6 / 4 |
| Constant slope | 42 / 35 | 34 / 29 | 2 / 4 |
| Broken reward | 42 / 34 | 38 / 28 | 5 / 3 |
| Regress winning changes | 46 / 38 | 36 / 29 | 7 / 3 |
| Mean winning change | 47 / 37 | 34 / 29 | 4 / 1 |

**Stop.** The quadratic controller tied the baseline at 78 and lost four stable returns. The median maximum change through tick 18 was .0275 rad. Predicting an ordering of measured actions does not establish control over unseen actions. The wins-only gain was one return above a mean. No claim about ongoing play or learning.

Under CL161 settings run module `scripts.continual.pair_curvature_score`, then `python -m scripts.continual.native_batch curvature_trials 0 1 2 3` and module `scripts.continual.curvature_score`. Prediction cost .53 CPU seconds. 1,733 native branches used 75.11 worker CPU seconds in 35.95 seconds elapsed. Applying the quadratic change plus quantization took 1.07 ms median, 5.47 p99 and 22.08 maximum, excluding the original readout and camera.
