# CL1130 · Side-camera replay and direct steering test

[Protocol](PROTOCOL.md) · [Streaming camera](../../scripts/continual/arc_axis.py) · [Simulation](../../scripts/continual/arc_axis_play.py) · [Audit](../../scripts/continual/arc_axis_score.py) · [Results](results.json) · [Tests](../../tests/test_changed_ball.py)

## Try the camera replay

From the repository root run `python -m scripts.continual.arc_axis` with Python 3.10+ and the public [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) commit available locally. Alternatively pass a path to an optical.csv in the same format. No device connection. Each row shows what slope was available before this drop, the forecast and actual horizontal offset in ball radii, and the read time and predicted low in milliseconds relative to activation. Unknown means an observation was unavailable. The first forecast uses no stored calibration.

The reusable Flight observer consumes one side-camera mark at a time. It returns a prediction after two visible marks following a low. A later frame must confirm the next low before the observer updates the shared Axis object. That update applies to future drops. Forecast times describe camera frames. Physical contact time, permissions and stopping require separate evidence.

## Simulated steering

The existing player estimates sideways ball velocity by removing vertical mixing estimated on the initial fall. With the original visibility requirements intact, use the learned [arc slope](../cl1129_image_shear/README.md) from previous completed drops instead when available. The sign changes because pixel y increases downward. Keep the [CL1128](../cl1128_changed_ball/README.md) rebound learner and joint controller. Replay the same eight offers and one hold per installation and rebuild the calibration independently from the detections.

| Calibration | Active seconds / 32 | Pairs | Through fourth | Total active | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|
| Initial fall each time | 23 | 5 | 2 | 32 | 6 |
| First completed arc | 22 | 5 | 1 | 31 | 6 |
| Updating arcs | 22 | 5 | 1 | 31 | 7 |

Updating gained one strike on 112802 but lost one each on 112808 and 112825. Added a preparation flag on 112804. Rapid turns fell from 2.04 to 1.66/s and measured jerk per speed stayed near 656. Five missed starts, no held actions, one open trajectory per player and no runs of eight. Keep the original steering. The forecast concerns relative position at the next visible low. The controller uses an instantaneous velocity relative to the initial paddle reference. These quantities can respond differently to paddle motion.

Run `python -m scripts.continual.native_batch arc_axis_play 0 1 2 3` then `python -m scripts.continual.arc_axis_score`. Generation 403.36 and replay 93.37 Python CPU seconds.
