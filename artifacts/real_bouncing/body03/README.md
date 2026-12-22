# Body 03 · Longer-horizon interventions

Run `python -m scripts.continual.bounce_effect_score`. The [protocol](PROTOCOL.md)
splits by whole launch. [Results](results.json) retain the 37 train and 33 test
arrival keys and per-arrival scores. 296 nominal assisted or historical motion
segments fit a shared starting point. Each test arrival contributes 28
comparisons, then a single action sequence with its measured consequence
to the updating models. Branches of a launch are correlated.

| Horizon / body | Online | Frozen | Cold | Rolled | Zero | Target | Wins / losses vs frozen |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 nominal | 0.424 | 0.424 | 1.074 | 1.964 | 1.497 | 5.808 | 15 / 17 |
| 2 weak | 0.444 | 0.482 | 0.943 | 1.990 | 1.514 | 5.769 | 23 / 9 |
| 6 nominal | 1.470 | 1.304 | 4.858 | 12.167 | 8.354 | 13.169 | 11 / 21 |
| 6 weak | 1.446 | 1.331 | 4.759 | 12.208 | 8.401 | 13.086 | 14 / 18 |
| 12 nominal | 2.133 | 2.100 | 8.842 | 39.796 | 25.657 | 14.484 | 14 / 18 |
| 12 weak | 2.235 | 2.176 | 8.861 | 39.708 | 25.579 | 14.482 | 13 / 19 |

All values before the last column are mean absolute action-effect errors
in milliradians. The trained predictor beats zero and target change at six
commands. Its online adaptation fails. On the weakened body the first five
arrivals give 1.350 online vs 1.288 frozen, later 1.464 vs 1.339. On the
original body the corresponding comparisons are 1.268 vs 1.164 and 1.507 vs
1.329. At two commands only, the online predictor improved on the weakened
arm. Keep that as an exploratory observation. The predictor does not choose
actions in the deployed path. The benchmark uses archived 60 Hz commands
and public unquantized observations. No physical adaptation is established.
