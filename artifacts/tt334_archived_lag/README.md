# TT334 — does learned actuator lag improve the ordinary body twin?

**No.** A small joint predictor readily beats persistence and the earlier TT295 low-order fit. It is far worse than the actual ordinary OpticalClinic twin. There is no basis for an output inverse intended to repair the twin's servo response.

The exact TT302 camera/encoder reissues supply all 29 original ordinary practice points. Standard stock command references are reconstructed from the recorded signed actions, the fixed ready command, and the verified TT332 rail increment and ordinary joint limits. The independent TT331 entry and direction-blind tapes additionally supply their observed references directly. The response being fit is the actually observed two-control encoder secant; there are no success labels, camera predictors, or acquired plan grafts in the fit. Whole-release exclusion and equal release weighting matter here. This is prediction under the same actually issued reference history, not validation of the effect of a counterfactual correction.

| Release-balanced two-control error | Persistence | Fixed TT295 | Same-form refit | Pose/slew/reversal fit |
|---|---:|---:|---:|---:|
| 12,769 moving clocks | 0.990 | 0.690 | 0.659 | 0.488 rad/s |
| 5,836 reversal clocks | 1.168 | 0.749 | 0.713 | 0.523 rad/s |
| 81 visible low-middle clocks | 1.109 | 0.697 | 0.690 | 0.537 rad/s |

The low-middle row is a public optical context proxy from the TT302 recordings. It is not the newer 44-start evaluator's true set of missed balls. The fitted model also does better than TT295 on the completely separate TT331 entry and blind trajectories. [Source-held forward prediction](archive-screen.txt)

Next we replayed the stock OpticalClinic's real encoder and reference history into its normal motor twin, without moving a live arm. At sampled clocks the twin starts from its ordinary seeded body estimate and projects the next two actually issued references, with no access to the next encoders. A second variant removes its initial position offset without altering virtual motion. The other forecasts use the exact same input and time. Convert the resulting encoder vectors to blade center and face with the stock FK.

| Same-clock blade-center RMS | Persistence | Fixed TT295 | Learned fit | Actual stock twin | Twin with offset removed |
|---|---:|---:|---:|---:|---:|
| 1,270 moving clocks | 17.66 | 13.97 | 9.02 | 0.27 | 0.19 mm |
| 597 reversal clocks | 20.71 | 16.08 | 9.87 | 0.37 | 0.25 mm |
| 81 visible low-middle clocks | 20.53 | 11.58 | 9.04 | 0.01 | 0.01 mm |

The learned low-middle face error was 1.95° RMS, versus below 0.01° at the displayed precision for the stock twin. Powering an inverse to outperform the weak low-order proxy would therefore disturb a trajectory the existing twin already predicts accurately. A 44-start low-middle audit also found that ten of eleven untouched misses had no accepted stock stroke to correct. Eight had an unaccepted preparation and two did not even select one. The dominant question is supplying a feasible movement, not faithfully tracking a missing one. No altered native player, calibration, or follow-up gap replay was run.

[Per-clock blade, face and joint endpoint errors](twin-endpoints.json) · [Original 44-start coverage](../tt330_tracking_preparation/ordinary/reach/pooled-stock.json)
