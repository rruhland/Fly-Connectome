# CL1138 · The moving paddle distorted the ball's apparent exit

[Protocol](PROTOCOL.md) · [Measurement](../../scripts/continual/exit_frame.py) · [Results](results.json) · [Synthetic test](../../tests/test_joint_box.py)

Use the same detection times, held scale, preceding arc, observation gaps and two visual lows as CL1135. After detecting the lows relative to the paddle, use the ball's coordinates in the stationary external camera to estimate the arc slope and post-strike sideways speed. Compare against simulated outgoing velocity on the same releases.

| Mean absolute error in mm/s | Exits | Relative | Fix horizontal only | Both axes fixed | Wrong direction relative → fixed |
|---|---:|---:|---:|---:|---:|
| CL1094 | 32 | 61 | 35 | 4 | 14 → 0 |
| CL1096 | 26 | 33 | 25 | 10 | 0 → 0 |
| CL1124 | 21 | 44 | 36 | 8 | 6 → 0 |
| CL1128 | 26 | 57 | 34 | 8 | 2 → 0 |
| CL1136 | 20 | 46 | 26 | 6 | 10 → 0 |

Across 125 observable exits, error fell from 49.25 to 6.93 mm/s with 32 fewer sign errors. The improvement survived removing the most favorable observation per panel. Starting one image later gave 7.31 mm/s and one sign error. This analysis reuses simulation histories with matched detections and a fixed side camera. It tests neither missed detections nor motion of a wrist camera. Paddle-relative measurements remain useful for where the ball will land.

The saved Desk 65 CSV only has relative positions. To check the result on a physical setup, retain separate ball and paddle centers in the same stationary image with paired frame and read times, held ball scale and missing marks. No physical verification or new motor settings. [CL1139](../cl1139_fixed_exit/README.md) tests the measurement in play.

Run `python -m scripts.continual.exit_frame`. Python CPU 2.25 s.
