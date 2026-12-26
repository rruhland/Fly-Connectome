# CL1123 · Grouping the calibration increments did not smooth the arm

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/even_setup.py) · [Replay](../../scripts/continual/even_setup_score.py) · [Results](results.json) · [Tests](../../tests/test_encoder_tail.py)

Hold the two [CL1122](../cl1122_centered_setup/README.md) calibration poses, their observation times and the subsequent controller fixed. Replace the timing of each joint's empty calibration movement with one contiguous run at one count per tick and a centered second count where needed. No extra time, steps above the prior limit or additional strokes. Compare the same CL1096 development installations, 32 offers and four held descents per player.

| With rebound memory | CL1096 original | CL1122 centered | Grouped |
|---|---:|---:|---:|
| Mean startup path, degrees | 14.81 | 13.27 | 14.07 |
| Median active speed, degrees/s | 5.89 | 6.07 | 5.96 |
| Median startup jerk per speed | 629 | 762 | 761 |
| Rapid turns/s during setup | .25 | .35 | .45 |
| Preparations with excessive blade movement | 3 | 1 | 1 |
| Active second on first offers / 4 | 2 | 3 | 2 |
| Later active seconds / 28 | 21 | 21 | 21 |

One initial window on the slow tool reached 1.011 mm, exceeding 1 mm. No other offer exceeded either threshold in any of the 13 overlapping windows. Measured movement during matched play was slightly smoother than CL1096, with 2.86 vs 2.96 rapid turns/s and median jerk per speed 661 vs 704. Grouped movement lost 109610 vs CL1122. Six missed starts, no active pairs and no held activations. Updating the rebound estimate gained seven later hits against fixed .8 without displacing any. The same seven hits benefited from memory in each calibration.

Reject the profile. Changes to command timing also affect the camera and joint estimates. No unique cause of the lost hit is established. These are repeated simulations. Stable movement under real loading remains unverified.

Run `python -m scripts.continual.native_batch even_setup 0 1 2 3`, then `python -m scripts.continual.even_setup_score`. Generation 332.85 CPU seconds and verification 85.60.
