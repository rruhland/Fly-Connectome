# Do the robot's encoders supply a useful extra impact cue?

Not on these recordings. A camera/command detector trained on delayed visual reversals found **14 of 22** touched misses. Adding the predicted-versus-measured body discrepancy at realistic 12-bit resolution still found 14. It made no median timing gain and raised false alarms on entirely untouched near-depth approaches from 12 to 14 of 38. The departure-direction readout also failed its accuracy gate. No new physical trials or credit rules are justified. [Presealed split and main gate](protocol.json) · [Main results](results.json) · [Optical gap follow-up](results-gap.json)

## What was available at each clock

The two completed TT75 streams contain 64 actual point tapes, 32 distinct measured releases played by each actor, and 33,552 issued controls. Both copies of a release are held out together. There are 310 distinct contacted offers, 22 touched misses on 18 releases, and 38 offered balls with no contact. The native event stream reports 312 contacts because a few offers record a further touch. At 60 Hz, the encoder at tick \(t\) measures what happened during the command already issued at \(t-1\). The models cannot use the action issued at \(t\), any later encoder, or any not-yet-acquired image. The first post-contact encoder sample is present for all 310 offers, including the two where play ended too soon for four additional control clocks and no visual teacher arrived.

A robust ridge fit predicts five encoder increments at the next clock from the three past increments, earlier positions and servo errors, reference increments, and issued controls. That fit never uses a contact label. It is trained again within every release split. An innovation is the difference between that prediction and the measured increment, plus its one-tick change. Encoders are rounded before fitting or subtraction to a 12-bit full-turn step (1.53 mrad or 0.088°). Full-precision data give an optimistic detection check. The median five-joint innovation is 10.9 mrad across all held eligible approach clocks with quantized encoders. This tests ideal quantization on the archived simulation data, not hardware backlash or an instrumented torque reading.

The comparisons include past ball approach alone, issued commands alone, both, and all already acquired public optics. A fixed retrospective near-depth comparison uses the eligible clock closest to 1.54 m of near-side depth from the old optical extrapolation in each genuinely untouched offer. It is separate from the pooled false-alarm count on all near-side noncontact clocks. Hit calls never count before the first physically observable encoder. All available recordings and missed offers stay in the denominator. [Per-offer clock and prediction receipts](receipts.json.gz) · [Gap-aware receipts](receipts-gap.json.gz)

## Results by label source

| Contact readout | All detected | Touched misses detected | False alarms at near depth on untouched offers |
|---|---:|---:|---:|
| Native-label bound, approach and commands | 234 / 310 | 12 / 22 | 7 / 38 |
| Native-label bound, approach and commands plus full-precision innovation | 224 / 310 | 11 / 22 | 7 / 38 |
| Native-label bound, approach and commands plus 12-bit innovation | 219 / 310 | 12 / 22 | 6 / 38 |
| Native-label bound, causal RGB plus command context | 290 / 310 | 18 / 22 | 22 / 38 |
| Same, with 12-bit innovation | 290 / 310 | 17 / 22 | 22 / 38 |
| Contiguous visual teacher, causal RGB plus command context | 54 / 310 | 0 / 22 | 1 / 38 |
| Same, with 12-bit innovation | 52 / 310 | 0 / 22 | 1 / 38 |
| Gap-aware visual teacher, causal RGB plus command context | 291 / 310 | 14 / 22 | 12 / 38 |
| Same, with 12-bit innovation | 291 / 310 | 14 / 22 | 14 / 38 |

The supervised bound uses true native contacts and separation velocities to fit only on other releases. Its inputs still contain no native truth. It shows how accurately the earlier approach and command phase can *predict* the hit clock, not how many hits could actually be confirmed by the body. Strong optimistic recall came with 22 false alarms on 38 untouched same-depth approaches.

A delayed camera-only teacher first required two unambiguous positive depth slopes after an incoming track. It labeled only 43 contacts and none of the touched misses. Inspection found a real observation gap at impact. In 234 of 310 cases there were fewer than two valid stereo fixes across the first four 120 Hz capture opportunities. A separate follow-up tested a fixed analytic ray intersection across up to 125 ms of obscuration. The delayed raw teacher then recovered a visual reversal in 296 cases within 120 ms, including eight touched misses. These labels may use delayed visual observations to estimate the earlier clock, but the model input at that clock remains causal and its held answers are judged against native truth. This is a follow-up on the same folds, not an independent new measurement. It uses the same detection thresholds and promotion rule.

The gap-aware classifier can call probable hits before that delayed visible turn. Encoders do not explain that lead. With the encoder contribution, 218 rather than 219 of 234 early-optically-sparse hits were called. Among the 286 jointly called contacts, encoders moved eight calls earlier and 18 later, with no median change. Per-clock false alarms rose from 28 to 33 of 4,188 same-phase negative ticks. Neither variant supplies trustworthy extra touch confirmation of weak terminal strokes.

For the directional regression, the evaluator generously gives both learners the true first post-contact clock. Both remained at the trivial all-positive direction accuracy for touched misses, 12/22 forward and 7/22 upward. From the gap-aware teacher, adding the innovation to the earlier command/approach model changed held mean absolute forward error from 3.24 to 3.25 m/s and upward error from 3.90 to 3.77 m/s. On the eight touched misses the delayed RGB trajectory could actually measure, its corresponding errors were 0.127 and 0.076 m/s at median 70.8 ms. This is selective coverage, not a result on the other 14. No threshold was swept or adjusted to improve those results.

## Reproduce

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.experimental.tt181_encoder_impact seal
python -m scripts.experimental.tt181_encoder_impact analyze
python -m scripts.experimental.tt181_encoder_impact gap
```
