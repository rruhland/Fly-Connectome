# CL1200 · Estimate external camera distance and aim together

[Protocol](PROTOCOL.md) · [Tool](../../scripts/continual/frame_fit.py) · [Simulation](../../scripts/continual/frame_fit_score.py) · [Results](results.json) · [Tests](../../tests/test_frame_space.py) · [Setup guide](../../docs/reconstruction/BOUNCE_CHECKS.md)

**72 of 96 simulated setups showed both tested hand positions after one assisted adjustment.** The initial image contains a stationary paddle and no ball. The simulated operator moves the camera along its viewing axis and changes its aim. Depth error is up to 12% of the requested movement and pitch error up to .55°. No action if the detector cannot see the paddle. Includes 17 such abstentions. All previously complete setups remained complete in this panel.

| Condition | Changed distance | Changed aim | Empty face detected after | Complete at both heights |
|---|---:|---:|---:|---:|
| Original | 0 | 0 | 79 | 31 |
| CL1198 angle | 0 | 69 | 79 | 55 |
| Only upward suggestions | 0 | 53 | 79 | 56 |
| Distance alone | 42 | 0 | 79 | 39 |
| Combined | 42 | 65 | 79 | 72 |

The radius of the paddle image gives a scale estimate assuming a 152 mm face and 540 pixel focal length. For apparent radius above 75 px, aim for 72 px and account for the contraction when placing the lower edge of the paddle face near row 420. Leave the aim alone between rows 410 and 440. The resulting mean absolute radius error was 1.50 px on the 42 shifted views. Perspective, lens distortion, angle and occlusion can invalidate that estimate. These are development settings.

On each of two new held pictures per setup, require external detections of the ball and face, upper margin and both hand edges. The gripper camera saw the ball on both images in all 96 setups. Adding this requirement did not further challenge the detector. The stationary pictures varied in geometry, grip, brightness and JPEG quality, with one low position at 210–260 mm and one high at 310–350 mm. No timing, identity, human adjustment time, motion or real release evaluated. [CL1201](../cl1201_distance_play/README.md) checks actual play.

| Example 0 | Initial | Adjusted |
|---|---|---|
| Paddle alone | [Original](0-original-empty.png) | [Moved](0-fit-empty.png) |
| High held ball | [Original](0-original-high.png) | [Moved](0-fit-high.png) |

Run `python -m scripts.continual.frame_fit_score`. Python CPU 32.32 s.
