# CL845 · Pitch adaptation helped on new setups, camera memory did not add a pair

[Protocol](PROTOCOL.md) · [Capture and play](../../scripts/continual/clock_replication.py) · [Chronological observations](history.json.gz) · [Verification](../../scripts/continual/clock_replication_score.py) · [Scores](results.json) · [Checks](../../tests/test_clock_replication.py) · [Full flights](../cl847_clock_ends/README.md)

**The active joint update passed its early test. The forecast adjustment missed replication by one pair.** Do not select another timing version on these offers. The constant captured all the improvement in fourths. The previous camera distribution improved age accuracy again but made no difference to pairs or fourths.

## Twelve fresh simulated releases and four held intervals per controller

The first four rows use [CL761](../cl761_common_lift/README.md) pitch-response learning within each drop. Frozen still uses the [CL844](../cl844_ready_clock/README.md) continued camera estimate and the same optical controller. A pair means active second and third impacts, through fourth requires all three. All counts include the common miss on 84501. No early or waiting activation or command displacement after preparation. Median host permission and first write 200 and 233 ms. First measured movement was 333 ms for original and 300 for every other controller.

| Compensation | Age error ms | Second | Pair | Through fourth | All active / near 16 cm | Edge / settled / open |
|---|---:|---:|---:|---:|---:|---:|
| Original 33.3 ms | 18.33 | 10 | 8 | 4 | 26 / 6 | 6 / 4 / 2 |
| Constant 50 ms | 17.50 | 10 | 8 | 7 | 32 / 12 | 4 / 4 / 4 |
| Per offer | 9.35 | 10 | 9 | 7 | 34 / 14 | 4 / 3 / 5 |
| Carry | 8.03 | 10 | 9 | 7 | 35 / 14 | 3 / 4 / 5 |
| Carry with frozen pitch | 8.03 | 10 | 7 | 6 | 28 / 4 | 4 / 4 / 4 |

Per-offer and continued timing gained the same single pair on 84506 and three runs through fourth on 84505, 84506 and 84511 over original. These all came on flexible blades. Compared with 50 ms they gained just the pair on 84502, on a rigid blade. Against frozen pitch the continued estimator gained pairs on 84502 and 84509 in separate rooms and fourth on 84505. No displaced pair or fourth in these comparisons. The two-second screen leaves 20 open flights. The maximum observed run so far is five on each controller.

| Controller | Median speed °/s | Median / max jerk per speed s⁻² | Reversals per moving s / max count | Median / max post-stop ° |
|---|---:|---:|---:|---:|
| Original | 14.65 | 579 / 934 | 16.58 / 30 | 1.55 / 2.60 |
| Constant | 14.86 | 536 / 1029 | 16.53 / 33 | 1.43 / 2.13 |
| Per offer | 14.14 | 530 / 1077 | 15.65 / 31 | 1.39 / 2.50 |
| Carry | 14.14 | 535 / 1080 | 14.08 / 30 | 1.44 / 2.27 |
| Frozen pitch | 12.20 | 697 / 902 | 17.06 / 33 | 1.39 / 1.64 |

Motion during play improved on median jerk per speed and reversal rate with learning. Worst jerk per speed on 84507 exceeded both fixed clocks. Travel after expiry rose vs frozen. Travel includes continuing in the same direction. Use a matched window to distinguish this from [post-motion rebound](../cl846_clock_rebound/README.md).

## Timing history and limits

Four rooms with 30, 70, 35 and 65 ms exposure ages. Only image marks, receipt times and measured pitch values inform the timing posterior. Recompute the history before verification, in order through every wait and room switch. The renderer supplies age solely for generating images and evaluating inference. At the unannounced 70 to 35 ms switch on 84509, the per-offer estimate was 52.72 ms and memory took it further away to 58.28. On the next release they recovered to 31.02 and 31.31. The rigid-only mean error was 11.37 ms, a four-read mismatch 26.97.

The arms share a separately supervised Ready move, synthetic body training, nominal grip center, holding posture and simplified views in play. The camera stream changes representation between body calibration, preparation and play. Pitch starts afresh. Only the camera posterior carries across releases. No real camera timing measurement, safe release guarantee, active table retention or physical result. Use [CL829](../cl829_gripper_reference/README.md) dependencies and run `python -m scripts.continual.clock_replication`, `python -m scripts.continual.clock_replication_score`, `python -m pytest -q tests/test_clock_replication.py`. Generation and verification used about 307.37 Python CPU seconds excluding Node.
