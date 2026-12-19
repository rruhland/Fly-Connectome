# CL638 · The learned direction of steering transfers on four first drops

[Protocol](PROTOCOL.md) · [Controls](../../scripts/continual/survey_steering.py) · [Rig selection](../../scripts/continual/steering_left.py) · [Verifier](../../scripts/continual/survey_steering_score.py) · [Tests](../../tests/test_survey_steering.py) · [Results](results.json)

The [CL596](../cl596_side_retest/README.md) comparison with fault knowledge changed both the fitted steering coefficient and extra transverse feedback. Also, changing the entire steering coefficient changes the static survey response. Independent reviewer drop_bottleneck identified both issues. Hold survey compensation fixed. Disable the extra echo, freeze the joint inverse from table play and use the vertical drive from the first forecast. Change only the transverse part of the observed approach. All moving players retain the same table training for other components. No outgoing target, requested height or bounce experience.

Four simulations on the clean [CL635](../cl635_static_selection/README.md) left camera pair with the tested pitch adjustment, ball 255 mm above the racket, fixed changed physics. Each entry is consecutive credited flights. All moving arms had three paired positions before first motion. Starts with opposite drift are mirror conditions, not four different installations.

| Roll | Drift m/s | Stationary | Intact | Survey alone | Reversed | Simple −.5 |
|---|---:|---:|---:|---:|---:|---:|
| −.92° | −.04 | 3 | 8 | 5 | 5 | 8 |
| −.92° | +.04 | 2 | 5 | 3 | 2 | 6 |
| +.92° | −.04 | 2 | 7 | 5 | 2 | 11 |
| +.92° | +.04 | 3 | 15 | 6 | 3 | 16 |
| Total | | 10 | 35 | 19 | 12 | 41 |

Removing the largest gain leaves seven more flights than survey alone and eleven more than reversed. Intact durations were 3.27, 1.98, 3.02 and 6.00 seconds, the last capped. Steering reduced lateral speed at the first apex vs survey alone on three of four drops. Intact used higher RMS motor effort than survey alone on all four. The active comparison with simple is especially informative. **The prior acquired a useful direction.** Its slope −.501127 was very close to −.5 and first-apex speeds matched, yet joint effort and later outcomes differed. A small difference can cross a quantization boundary. No advantage for the numerical fit or online learning. No claim of robust transfer across camera pairs. Alignment, posture, timing, flight model and mapping through tool geometry remain engineered. Detectable lead before contact was only 2.08 ms on two intact trials. Simulation only.

Each record passed independent public reissue, matched sensor prefix and quantized write checks. The initial launcher routed slots 2 and 3 to the other rig and the rig assertion stopped both before evaluation. Preserved slots 0 and 1. Routed 2 and 3 to the same left rig and verified all conditions. With the original private simulation profile use `python -m scripts.continual.native_batch survey_steering 0 1`, `python -m scripts.continual.native_batch steering_left 2 3` and `python -m scripts.continual.survey_steering_score`. Primary implementation and verification. Successful records and audit used 426.08 CPU seconds.
