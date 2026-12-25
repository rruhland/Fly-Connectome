# CL1009 · What stayed the same when the wrist moved?

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/camera_offset.py) · [Replay](../../scripts/continual/camera_offset_score.py) · [Results](results.json)

**Learning the bias of a stationary external camera reduced tilt after wrist changes from 1.47° to .31° vs CL1006. Both made three pairs on those eight drops.** Keep the estimate for testing. It produced two extra pairs vs locking the calibration, below the required three, and one fewer than CL1006 closest. The largest benefit was alignment on the first offer after a change. Setup movement and time are unchanged from CL1006.

Use the apparent side slope during the last five idle camera readings and subtract the median pitch derived from joint readings. The difference includes grip and camera contributions. The first physical calibration supplies one estimate of the camera contribution. After each observed flight, use the measured correction and issued starting posture to infer another estimate. Average the available estimates. Reconstruct them from the archived views and encoders at each decision. The locked control stores the first bias only. Both also adapt their control within each offer. No grip, camera or change labels. The external camera remained stationary by construction in each session. All releases had usable idle readings. This experiment cannot show robustness to external camera motion or obstructed backgrounds.

| Method | Later pairs | Through fourth | Active hits | Tilt on new combinations / 12 | Tilt after grip change / 8 | Tilt after wrist change / 8 |
|---|---:|---:|---:|---:|---:|---:|
| Update bias | 21 | 17 | 97 | .34° | .39° | .31° |
| Lock bias | 19 | 14 | 89 | .53° | .53° | .65° |
| Closest wrist example | 22 | 16 | 90 | 1.17° | .57° | 1.47° |
| Recalibrate every time | 21 | 18 | 95 | .53° | .56° | .40° |

On all 36 later offers mean tilt was .42° updating, .64° locked, .70° closest and .48° recalibrating. Both gains vs locked held after the same setup was repeated. No losses vs locked and a one-pair advantage after removing the best session. One gain and two losses against closest. Over 44 matched active seconds each vs locked, measured turns/s 15.64 vs 15.34, rapid turns/s 2.68 vs 2.50 and median jerk/speed 720 vs 722. Four post-return flags each and worst 100 ms blade path 1.47 vs 1.42 mm. Same five missed launches with all four policies. No early starts or activations on four held descents. Two-second assisted simulations.

Use CL1008 dependencies. Run `python -m scripts.continual.native_batch camera_offset 0 1 2 3` and `python -m scripts.continual.camera_offset_score`. Recorded Python CPU 455.90 s excluding Node.
