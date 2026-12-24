# CL931 · Feedback recovered direction but overstated continued movement

[Protocol](PROTOCOL.md) · [Estimator and replay](../../scripts/continual/release_dynamics.py) · [Results](results.json) · [Tests](../../tests/test_release_dynamics.py) · [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65)

**Keep this out of control.** Forecast encoder travel over three 30 Hz exchanges given a constant target. Predictors trained on earlier physical activations improved direction from 36 to 53 correct out of 69 resolved pitch movements. A stationary forecast still gave smaller absolute error. Continued fitting reduced error against fixed and cold starts, but fixed got one more sign correct.

| Prediction | MAE ° | Direction / 69 | Retained / 28 | Rewritten / 41 | First window MAE ° |
|---|---:|---:|---:|---:|---:|
| Still | .1141 | 0 | 0 | 0 | .1695 |
| CL918 table | .1543 | 36 | 4 | 32 | .2164 |
| CL918 commands | .1504 | 36 | 4 | 32 | .2070 |
| R7 then R8 updating | .1466 | 53 | 21 | 32 | .1807 |
| Same with write receipt | .1472 | 53 | 21 | 32 | .1785 |
| Only learn on holds | .1384 | 52 | 22 | 30 | .1840 |
| R7 fixed | .1498 | 54 | 22 | 32 | .1770 |
| R8 cold | .1648 | 51 | 20 | 31 | .2173 |
| Reset each activation | .1700 | 42 | 18 | 24 | .2144 |

The new predictor shares a direct three-step regression across pitch axes. Inputs are current tracking error and four changes each in encoder and command, including averages on the other two axes. After observing the result, regress on the intervening three command increments as well. During prediction those three terms are zero by construction. This allows learning from active moves without crediting all resulting motion to inertia. Only the receipt variant uses the current logged write decision. Future writes serve only to train after the interval and to identify unchanged targets for evaluation.

An independent review found that the [CL918](../cl918_pending_travel/README.md) table predictor got just four signs right on 13 windows starting without a new write. Including hold starts with a write, these are 37 overlapping windows in seven activations. Only nine uninterrupted holds contribute first windows. Of the 28 retained movements at least one encoder count in magnitude, 20 come from activation 56. Without it, carry gets 5/8 retained signs and 37/49 overall. Its overall error is .1530° versus .1099° still. The retained starts cluster at the end of activations. This comparison cannot attribute motion to writing or retaining the profile.

Equal weight per contributing activation for MAE. Earlier R7 means 41–50. R8 means 51–58. No three-step hold on 55. Known data with no new physical intervention, source and hash in results. Run `python -m scripts.continual.release_dynamics`. Recorded CPU .22 s.
