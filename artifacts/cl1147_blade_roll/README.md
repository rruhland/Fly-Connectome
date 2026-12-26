# CL1147 · Estimate the camera angle before release

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/blade_roll.py) · [Simulation](../../scripts/continual/blade_roll_play.py) · [Replay](../../scripts/continual/blade_roll_score.py) · [Results](results.json)

Replay [CL1146](../cl1146_camera_bump/README.md) from the beginning. Infer the inclination of the dark face from its ellipse in the first decoded external frame. The pose variant subtracts the learned mount angle and the three pitch encoder angles at the end of preparation. The adaptive variant additionally carries the mean error measured from previous visible falls, including denied starts. Recover the absolute estimate by adding the applied rotation back to the observed residual. Bound correction to ±15° and hold for that offer. Preserve wrist images, body adaptation and all release checks. No new command generator.

| Four setups, 32 releases | Starts | Active second | Pairs | All active | Active on first moved / restored | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|
| Uncorrected | 22 | 18 | 6 | 25 | 2 / 3 | 5 |
| Latest fall | 25 | 20 | 5 | 25 | 0 / 2 | 6 |
| Blade | 30 | 23 | 9 | 33 | 3 / 3 | 7 |
| Blade and pose | 30 | 24 | 7 | 33 | 3 / 3 | 6 |
| Pose and learned bias | 30 | 24 | 8 | 33 | 3 / 3 | 7 |

All three new observers started on four of four first moved drops and three of four first restored drops. Their total hit gains survived dropping the strongest setup. Their combined transition gains over uncorrected did not. All lost 114603 relative to uncorrected. Blade alone also lost 114617 relative to both controls. Pose retained every active second and pair versus latest fall. Matched rapid turns 2.69 vs 2.61/s, measured jerk per speed 683 vs 695. Preparation flag 114622 appeared and 114626 cleared. Updating the bias added no total hits. Four held trials per player stayed inactive. Median one for each. One open trajectory per new observer at the two-second horizon. The initial landing is passive. An active second requires upward paddle speed above 50 mm/s at the next contact and at least 45 mm rise. Pairs require consecutive active second and third contacts. Total hits can include later isolated successes.

Verification replays decisions and motion from saved detections, checks the first exposure precedes the drop, independently reconstructs the angle from the recorded ellipse and checks each bias against prior observed falls. It does not regenerate every frame. See [fresh installations](../cl1148_roll_grip/README.md) and [false decisions](../cl1149_roll_challenge/README.md). No physical qualification.

Run `python -m scripts.continual.native_batch blade_roll_play 0 1 2 3` then `python -m scripts.continual.blade_roll_score`. Generation 443.99 and replay 133.89 Python CPU seconds.
