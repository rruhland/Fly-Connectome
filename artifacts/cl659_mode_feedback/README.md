# CL659 · An online value model gained two returns and lost seven stable ones

[Protocol](PROTOCOL.md) · [Native branches](../../scripts/continual/mode_feedback.py) · [Learner](../../scripts/continual/mode_value.py) · [Evaluation](../../scripts/continual/mode_feedback_score.py) · [Results](results.json) · [Tests](../../tests/test_effect_modes.py)

Learn from 93 CL658 practice arrivals with all 13 choices graded. One total observation weight per arrival. Features are a standardized public forecast and direction with an intercept, crossed with the intercept, the six signed coordinates and their squares. Fit ridge regression around .5 with penalties one on common difficulty and eight on action effects. Carry recursive least squares through 122 CL488 and independently 66 CL523 historical arrivals. On each, predict all choices, commit to one and receive only that movement's legal bit. Update the inverse covariance and weights immediately. Only the auditor reads the other awards and the shifted trials. The original incoming histories are fixed, so later arrivals do not depend on what this policy did.

| Greedy policy | CL488 legal / stable | CL523 legal / stable | Combined |
|---|---:|---:|---:|
| Carry | 88 / 74 | 42 / 36 | 130 / 110 |
| Unchanged | 88 / 81 | 40 / 36 | 128 / 117 |
| Reset per start | 83 / 71 | 43 / 36 | 126 / 107 |
| Frozen practice | 87 / 75 | 42 / 36 | 129 / 111 |
| Cold online | 90 / 78 | 41 / 37 | 131 / 115 |
| Permuted practice then online | 84 / 72 | 41 / 32 | 125 / 104 |
| Permuted frozen | 88 / 68 | 41 / 33 | 129 / 101 |

Carry changed 177 of 188 decisions relative to the center. It saved ten and displaced eight. The one nominal gain over frozen vanished when removing the most improved launch. No acquisition or continual advantage. Stop this predictor.

## Exploration

[Foster and Rakhlin, 2020, Algorithm 1](https://proceedings.mlr.press/v119/foster20a.html) gives less likely actions probability inversely related to predicted loss above the best. I checked the [Vowpal Wabbit implementation](https://github.com/VowpalWabbit/vowpal_wabbit/blob/00196b35f63bcb8a6d66966e2b4cf67d6a2bd335/vowpalwabbit/core/src/reductions/cb/cb_explore_adf_squarecb.cc#L107-L144) and used the version without elimination. The denominator was 13 plus ten times the square root of step times the predicted gap. All remaining probability went to the predicted best. Realizability of the regression class is unverified, so no theoretical guarantee is assumed.

Over 64 matched random streams, SquareCB averaged 85.89 and 40.33 legal versus uniform 86.31 and 40.39 and greedy 88 and 42. Freezing each resulting model and testing greedily on the opposite roster gave 41.03 and 84.50 versus uniform 40.50 and 85.36 and greedy 41 and 85. These are repeated decisions on the same tables. More exploration alone did little here. [Theodorou, Buchli and Schaal, 2010](https://proceedings.mlr.press/v9/theodorou10a.html) instead weight policy perturbations using observed trajectory costs. This suggested asking whether a shared continuous direction can be learned offline and modulated with sparse new optical evidence in [CL660](../cl660_departure_credit/README.md). Our simple signed average omits their path integral model and temporal weighting.

Run `python -m scripts.continual.native_batch mode_feedback 0 1 2 3` then `python -m scripts.continual.mode_feedback_score`. All commands and native branch replays verified. Primary implementation and verification, 221.68 CPU seconds.
