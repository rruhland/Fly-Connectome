# CL1712 · Predicting motion after the target stops changing

**The new forecast missed eight of nine large movements on the real recordings.** Keep it out of stopping and clearance decisions. The simple [CL1156](../cl1156_hold_forecast/README.md) comparison had lower mean absolute error and also missed seven.

[Protocol](PROTOCOL.md) · [Online estimator](../../scripts/continual/remaining_motion.py) · [Evaluation](../../scripts/continual/remaining_motion_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_remaining_motion.py)

Before each command, predict the signed change on each pitch axis in one, two and three reads if the current target stays fixed. Fit a recursive linear model per horizon using the last eight issued increments, four encoder changes and target gap. Each completed example also includes any target changes that actually intervened, allowing training on moving as well as stationary sequences. No future writes enter a prediction. All unissued changes have value zero at forecast time. Initialize the command terms with the CL952 table impulse estimates. Reset all pending measurements at movement boundaries.

Only grade when three writes stay unchanged from the preceding target. The target statistic is the greatest absolute encoder displacement from the current reading, over the three axes and three future reads. Count events at the historical three-count threshold of .264°. The new forecast calls an event when its estimated peak meets the same threshold. The earlier nearest-examples method uses probability ≥.5.

| Learner | Recorded peak MAE ° | Missed / false | Simulation peak MAE ° | Missed / false |
|---|---:|---:|---:|---:|
| Online | .1108 | 8 / 2 | .0483 | 17 / 9 |
| Freeze at split | .1085 | 8 / 1 | .0444 | 23 / 7 |
| Restart at split | .1061 | 7 / 1 | .0458 | 17 / 8 |
| Fixed table | .1325 | 8 / 3 | .0423 | 27 / 1 |
| Start from zero | .1260 | 8 / 5 | .0531 | 17 / 7 |
| Ignore intervening writes | .1029 | 8 / 2 | .0484 | 14 / 10 |
| Learn only during holds | .1147 | 7 / 1 | .0454 | 21 / 8 |
| Nearest examples | .0898 | 7 / 2 | .0430 | 27 / 6 |

Public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) 41–50 then 51–58 yielded 37 scored windows and nine events across seven contributing movements. These overlapping windows include rounding effects. In [CL1709](../cl1709_plant_switch/README.md) the first two offers in each setup precede the test. The changed and restored phases contributed 487 scored windows and 47 events, many after expiry. During the change online beat frozen .0493° vs .0629° but after restoration it lost .0476° vs .0293°. Predicting the positions of the encoders does not cover grip or blade motion.

Run `python -m scripts.continual.remaining_motion_score` with the output absent, the public Git object available and the [CL1709 environment](../cl1709_plant_switch/README.md#reproduce). CPU 1.13 s. An initial run stopped on the baseline's handling of NumPy booleans. Convert replay angles to Python floats at import.
