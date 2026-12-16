# CL316 · Repeated wrist-only flights with the same joint servo

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/visible_returns.py) · [Trials](../../scripts/continual/visible_returns_trials.py) · [Reissue](../../scripts/continual/visible_returns_score.py) · [Results](results.json)

**The wrist-only player stayed active to two seconds on four of four new releases** with 6, 5, 5 and 5 legal flights. Leveling with the same table calibration earned 3, 4, 3 and 3, then lost every ball before two seconds. Both physics profiles improved. The two-camera result failed. Requiring simultaneous stereo detections made most frames unusable. This does not imply that the external view contains no information.

| View | Controller | Flights by release | Usable packets | Still active at two seconds |
|---|---|---|---:|---:|
| Wrist | Steering | 6, 5, 5, 5 | 470 / 480 | 4 / 4 |
| Wrist | Leveling | 3, 4, 3, 3 | 304 / 334 | 0 / 4 |
| Wrist plus external | Steering | 1, 3, 3, 3 | 23 / 266 | 0 / 4 |
| Wrist plus external | Leveling | 1, 4, 3, 3 | 25 / 304 | 0 / 4 |

## What the controller did

The joint servo is exactly the one in [CL312](../cl312_unassisted/README.md). The goal conversion uses a centered, near-horizontal starting configuration and an optical estimate of when the ball will cross a fixed height. From up to six successive positions, fit a short free flight and renew the requested joint posture and velocity on each usable observation. A new visible rise interrupts the old fit. The intended flight rises 14 cm and returns to the starting center. The changes in ball velocity and paddle normal speed use the table impact coefficient from [CL315](../cl315_drop_velocity/README.md), table-derived calibration and TT1065 body map. The controller receives no simulator events, score, programmed waveform or bounce practice. Both variants use a nominal gravity prior. The fitted movement consequences are frozen. Updating a short track of the ball has yet to establish continual learning.

The wrist mount is the simulated gripper camera, 124° vertical field of view. It observes the white ball by angular size with a known 40 mm diameter. Hybrid triangulation requires both cameras in each of two adjacent frames. No fallback. Neither strategy learned the observation geometry from these releases. The original setup supplies the tool-specific table history and a centered release. Test different starts, changed physics and a longer horizon before drawing general conclusions.

All 16 trials had matching RGB digests, rate reissue and independent native world and contact replay. Worker CPU 171.58 seconds. All 1,384 rendered steps missed 16.67 ms under load. The policy itself missed none, p99 2.42 ms. These are simulated-time results only. In a scratch checkout with CL161 settings run `python -m scripts.continual.visible_returns_trials SLOT` for 0–3, then `python -m scripts.continual.visible_returns_score`.
