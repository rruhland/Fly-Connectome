# CL1025 · A better clock helped later hits and increased rapid reversals

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/session_clock.py) · [Verification](../../scripts/continual/session_clock_score.py) · [Results](results.json)

**All 22 earlier runs through contact four were preserved and four were gained. Active pairs stayed at 29/48. Rapid reversals rose 21%.** Keep the clock estimator experimental. The movement change fails the registered criteria.

During the existing 3.67 s empty movement in each [CL1012](../cl1012_variable_setup/README.md) session, use 106 external images and quantized encoder readings. The [CL1024](../cl1024_body_clock/README.md) estimate is used where the public observer expected 50 ms. A separate simulated image stream provides the sparse calibration endpoints. No extra motion, simulated age supplied to the learner or change to release logic. Use the same clock through grip, wrist and external camera changes. The simulated transport age stays constant within each session.

| Session | Estimated / actual age, ms | Pair change | Through fourth change | Active hit change |
|---|---:|---:|---:|---:|
| 1 | 47 / 45 | 0 | +2 | +3 |
| 2 | 58 / 61 | −1 | +1 | 0 |
| 3 | 60 / 58 | +1 | 0 | +3 |
| 4 | 36 / 37 | 0 | +1 | +1 |

**Observation.** Age MAE 2.00 vs 9.25 ms. On the unchanged 37 earlier [CL1022](../cl1022_seen_contact/README.md) labels, median absolute third contact error fell from 9.13 to 2.09 ms. One wrong event still missed by 365 ms. These retrospective times did not drive play.

**Closed loop.** Rebuilt the clock, replayed the controller and verified command and actuator histories. Median longest active run 3 vs 2 within two seconds, total hits 129 vs 122 and 43 in band each. One pair gained at 101237, one lost at 101220. Through fourth gained 101204, 101208, 101216 and 101247. At lower rebound 9 vs 8 pairs, 7 vs 5 through fourth and 42 vs 39 hits. At higher rebound 20 vs 21 pairs, 19 vs 17 through fourth and 87 vs 83 hits. Both saw three cold pairs, 13 cold hits and the same eight missed launches overall. No early writes or held activations.

Over 58.57 matched active seconds, measured turns/s 16.22 vs 16.07, rapid turns/s 2.75 vs 2.27, median jerk/speed 710 vs 689 and seven vs six preparation flags across all offers. Four previously examined histories, passive opening, intermittent supervision and two-second censoring. No hardware validation. Compare fresh motion and response timing jointly before promoting.

Run `python -m scripts.continual.native_batch session_clock 0 1 2 3` then `python -m scripts.continual.session_clock_score`. 296.59 Python CPU seconds excluding Node.
