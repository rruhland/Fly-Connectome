# Learning a table bounce for the moving wrist camera

The [TT1123 wrist-only sensor](../../scripts/experimental/tt1123_wrist_phase.py) earned **27 of 32 possible legal returns** on eight historical [TT1054](../tt1054_wrist_streaks/README.md) starts. The earlier wrist sensor earned 16 under the same scoring cap. Six starts reached the cap and none failed immediately. The two starts that ended before four each scored less than the original wrist controller. These are historical probes with a four-return limit. [TT1126](../tt1126_wrist_fresh/README.md) evaluates complete streaks separately.

| Historical assignment | Exposure | Original wrist, first four | Calibrated wrist, first four |
|---|---|---:|---:|
| 8205 | Compact | 2 | 4 |
| 5167 | Lateral | 0 | 4 |
| 14293 | Compact | 0 | 4 |
| 12404 | Lateral | 4 | 2 |
| 4830 | Compact | 0 | 4 |
| 13355 | Lateral | 4 | 4 |
| 6910 | Compact | 4 | 4 |
| 13260 | Lateral | 2 | 1 |

The motor started from the same [TT937 checkpoint](../tt937_public_player/README.md) and carried its own scoreboard learning across starts. The original arm played to each fault and saw extra returns before later starts. The new arm stopped at four legal returns or its first fault. Continuations after the partner's errors retained the score. A serve earned zero. The machine, historical opponent requests and intended first deliveries were matched at each start. Later flights can change with the issued commands.

## Why the sensor changed

[TT1120](../tt1120_wrist_audit/README.md) repeated the original signed movements while measuring the ball's orange silhouette in the 384 × 288 wrist image. The earlier range estimate was unreliable as the ball reversed vertical direction. In a six-frame window a fit that missed the impact could become badly distorted, then stay unreliable for several more controls. One earlier trajectory supplied only 26 of 32 incoming estimates.

[TT1121](../../scripts/experimental/tt1121_wrist_rebound.py) estimates a common bounce position and continuous time between exposures. It fits a descending and a rising trajectory to the same moving-camera measurements. The angular location, apparent size, known 40 mm ball diameter and capture-time encoders constrain each point. The prior for the table height and velocity change comes from TT37 stereo observations of impacts. The effective impact height is the intersection of the two fitted flight arcs, which can lie below the height at first touch. The fit uses small weighted least-squares problems. It sees neither hidden contact events nor native ball position, velocity or spin.

[TT1122](../tt1122_wrist_pilot/README.md) found that the more accurate trajectory alone lost a live opening. The descending estimates had a systematic range discrepancy against stereo on the first two TT1051 practice launches. TT1123 fitted two coefficients for displacement and velocity along the viewing direction, proportional to squared range. It used seven public optical comparisons from those two practice paths. It also restored the motor's earlier timing convention by extrapolating the last even-tick reading on odd ticks. These two changes were tested together.

The original wrist camera orientation is still calibrated from TT1051's two prior left-plus-wrist paths. During play only the 30 Hz wrist stream and encoder readings enter this sensor. The 60 Hz motor receives the six optical components or a missing reading, joint positions, the commanded reference and public scores. No gradient training is used.

## Historical development and transfer

| Earlier launch panel | Original wrist | Joint impact fit | Fit with range and timing calibration |
|---|---:|---:|---:|
| TT1051 fixed commands, estimates per incoming tick | 111/116 | 116/116 | 116/116 |
| TT1051 fixed commands, velocity error at 90th percentile | 4.106 m/s | 0.234 m/s | 0.235 m/s |
| TT1052 fixed commands, estimates per incoming tick | 170/192 | 192/192 | 192/192 |
| TT1052 fixed commands, velocity error at 90th percentile | 3.487 m/s | 0.193 m/s | 0.195 m/s |
| TT1052 live openings | 5/6 | 4/6 | 6/6 |
| TT1052 live returns, cap two per start | 9/12 | 8/12 | 12/12 |

Optical comparisons use the TT1051 incoming window and only available estimates. Ticks within an approach are correlated. TT1052 informed development. The TT1123 fit and code were then fixed for the TT1054 transfer test. The [independent reissue](replay.json) checked all 5,459 signed controls over 21 points from the two changed TT1052 live runs and the TT1054 transfer. Encoders, event hashes and legal scores matched.

The setup retains the original simulated TT1054 57° mount. The adjacent jaw and blade have a [known overlap](../tt1063_bounce_replay/README.md). Independent replay verifies simulated scoring. It does not establish CAD clearance, a buildable grasp or real hardware performance.

[Transfer protocol](protocol.json) · [Scores](summary.json) · [Live runner](../../scripts/experimental/tt1124_wrist_transfer.py) · [Correction coefficients](../tt1123_wrist_phase/scale.json) · [Tests](../../tests/test_tt1120_wrist.py)

Run the existing hash checks and matched-score report from the repository root. The live runner resumes from completed starts. Use the verify stage to reissue all three pilots.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1124_wrist_transfer report
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1124_wrist_transfer verify
taskset -c 1 .venv/bin/python -m pytest -q tests/test_tt1120_wrist.py
```
