# CL844 · Empty arm motion reveals some camera delay

[Protocol](PROTOCOL.md) · [Inference](../../scripts/continual/ready_clock.py) · [Reissue](../../scripts/continual/ready_clock_control.py) · [Controller](../../scripts/continual/ready_clock_control.cjs) · [Estimates](calibration.json) · [Replay and scores](results.json) · [Tests](../../tests/test_ready_clock.py)

The 18 [CL834](../cl834_crossed_desk/README.md) drops and six waits use their existing visual tilt correction. On its way to Ready, the arm already moves when there is sufficient estimated tilt. Match the vertical side-view displacement during that adjustment to measured joint responses, using [CL841](../cl841_wrist_rebound/README.md) to decide when to integrate over four possible tool responses. Each candidate delay fits an offset and a scale within .75–1.25. With .5 mm assumed noise, combine relative likelihoods on 20–80 ms in 2.5 ms steps with a 50 ± 15 ms prior. Carry mixes equal parts of that prior and the previous posterior before each offer, including all waits, without a change label. Without evidence a fresh estimate stays at 50 ms.

The evaluator selects original rendered measurements from the matched scenarios. The estimator gets timestamps, image marks and measured pitch counts. Only the posterior mean goes to the forecast before play. There is no new motion and no change to release permission, optical tracking or expiry. The same age applies for the entire drop. The pitch learner updates within a drop. Only the camera distribution crosses attempts.

| Forecast assumption | Age error ms | Active second | Pair | Through fourth | All active / near 16 cm | Speed °/s | Jerk / speed | Turns / moving s | Post-stop ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original 33.3 ms | 16.67 | 11 | 9 | 7 | 38 / 12 | 14.84 | 706 | 17.07 | 1.74 |
| Constant 50 ms | 10.00 | 15 | 11 | 8 | 46 / 15 | 13.99 | 624 | 16.68 | 1.40 |
| Per offer | 6.96 | 14 | 12 | 9 | 51 / 19 | 14.43 | 621 | 16.61 | 1.47 |
| Carry | 6.20 | 15 | 12 | 10 | 55 / 18 | 15.21 | 619 | 16.93 | 1.52 |
| [Supplied age](../cl843_clock_ceiling/README.md) | 0 | 14 | 12 | 10 | 49 / 19 | 14.75 | 613 | 16.06 | 1.30 |

The rigid-only timing estimate averaged 8.67 ms error and a four-read mismatch 24.47 ms. Carry reduced errors on fast exposures from 6.38 to 5.70 ms and slow from 7.53 to 6.69. Both controllers passed the original comparison. Against 50 ms both gained a pair on 83409 and fourth on 83416. Carry also gained fourth on 83405. No displaced pair or fourth. Both missed two releases, with no early or held actions. Four edge, six settled, eight open at two seconds for each. The best ongoing run in either arm was five.

**Do not credit memory yet.** One extra fourth and no extra pair fail the carry criterion. The constant already accounted for much of the improvement. Speed, turns and post-stop travel under carry all exceeded the constant. This roster supplied the timing hypothesis. Replicate on changed exposures and arm histories. The synthetic observer relies on assumed geometry, a supervised body model, a separate empty Ready adjustment and simplified play views. A timing estimate can absorb modeling errors. No measured real-camera accuracy, sustained bounce, pure table transfer or hardware result.

Use [CL829](../cl829_gripper_reference/README.md) dependencies. Run `python -m scripts.continual.ready_clock`, `python -m scripts.continual.ready_clock_control` and `python -m pytest -q tests/test_ready_clock.py`. About 163.46 Python CPU seconds excluding Node and tests.
