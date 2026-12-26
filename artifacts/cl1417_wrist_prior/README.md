# CL1417 · Transfer startup calibration through a passive wrist image

[Protocol](PROTOCOL.md) · [Fit](../../scripts/continual/wrist_prior.py) · [Model and results](results.json) · [Held-out study errors](folds.json)

Train from **88 prior simulated installations** in 22 studies. Predict the public estimate that followed a moving-arm calibration, using a wrist descriptor measured at rest. The descriptor takes medians over five empty images. It includes shape ratio, displacement along the short axis, center coordinates, apparent radius and axis angle. Each historical setup contributes its first example once. Training uses ridge regression with no backpropagation. Simulator angles are used only for scoring.

| Mean absolute tilt error, degrees | Zero | Active calibration | Shape | Shape and position | All six |
|---|---:|---:|---:|---:|---:|
| CL1412 repeat | 3.38 | .26 | 2.21 | 1.60 | 1.49 |
| CL1412 fresh | 3.40 | .53 | 2.59 | 1.64 | 1.44 |
| CL1414 fixed | 3.38 | .19 | 1.13 | 1.26 | 1.11 |
| Same fixed rooms without initial movement | 3.38 | .19 as reference | 1.16 | 1.30 | 1.12 |

Each row has four starts. The six-feature estimate got the direction right in all twelve setups. The simpler two-feature model also got all signs right. Only two of four stationary starts had errors within 1°. Two negative grip angles of −3.5° and −3.3° were estimated at −1.04° and −1.50°. Leaving out each old study in turn gave 1.03° average absolute error vs the calibration teacher, .013° mean signed error, 1.35° standard deviation and 2.14° 90th percentile absolute error. The four stationary predictions changed by .26–.64° across these fits. These checks cannot isolate lens rotation or guarantee a working prediction on a real wrist. [CL1418](../cl1418_wrist_start/README.md) tests actual simulated play.

Run `python -m scripts.continual.wrist_prior` then `python -m scripts.continual.wrist_prior_check`. CPU 3.41 s for model and test. The supplemental check uses the same fitted dataset.
