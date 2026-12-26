# CL1422 · Can a second stationary camera help?

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/two_stills.py) · [Results](results.json) · [Behavior](../cl1424_stereo_start/README.md)

**Yes for initial angle estimation.** Train ridge regression on the first stationary external ellipse and the empty wrist view from the 88 earlier setups in CL1417, with the public outcome of the original multi-pose calibration as target. The refitted wrist control reproduced the CL1417 model. The two-view model adds the external center, major axis angle and two radii. No correspondence points, paired depth calibration or simulator pose inputs. Only the evaluator measures true angle.

| Development setups | Mean absolute error in degrees, wrist / external / both | Paired 90th percentile | Paired sign |
|---|---|---|---|
| 12 prior starts, initial external view and post-probe wrist | 1.35 / 1.37 / 1.12 | 2.01° | 12/12 |
| Four CL1420 stationary, no probe | 1.65 / 1.69 / 1.42 | 2.06° | 4/4 |
| 64 independently varied stationary scenes | 1.10 / 1.31 / .93 | 1.93° | 56/64 |

All scenes had two usable ellipses. CL1420 wrist features reproduced exactly. The independent scenes vary blade tilt ±5°, external roll ±9° and tilt ±6°, wrist placement, lever and grip offset. The first draft of the independent renderer mistakenly rotated the wrist lens with the paddle. The recorded run uses the same gripper-fixed camera transform as play. The improvement in average error did not resolve every ambiguous setup. No physical calibration.

Run `python -m scripts.continual.two_stills`. Final run 20.85 CPU s.
