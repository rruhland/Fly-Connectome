# CL1035 · The wrist camera measured its own delay

[Protocol](PROTOCOL.md) · [Images and estimator](../../scripts/continual/wrist_clock.py) · [Results](results.json)

**The wrist estimated exposure age with 3.08 ms mean absolute error over eight pairs of simulated delays.** The two delays were ordered correctly in every setup. The known size of the change was recovered within 1.16 ms on average. The learner received no external camera estimate.

Use [CL1004](../cl1004_motion_axes/README.md)'s existing empty motion. Track corners in the top half of the upright wrist image relative to the first frame with Lucas–Kanade optical flow. Reject inconsistent reverse tracks, then fit the common displacement at a fixed point using a robust affine fit. Jointly estimate a local projection of encoder pitch sum and pan and its timing against the measured displacement. The fixed-image control returns 50 ms.

| Mean absolute error in ms | Rigid | Flexible | All |
|---|---:|---:|---:|
| 50 ms | 12.77 | 13.82 | 13.30 |
| Joint principal components | 8.36 | 9.93 | 9.15 |
| Pitch sum and pan | 2.89 | 3.27 | 3.08 |

The last estimator had +2.02 ms signed bias. Both CL1035 checks passed. Nested scores from the CL1023 utility retain its older ten-pair criterion, unreachable on this eight-pair panel. The relevant checks are `summary.absolute` and `summary.relative`.

A textured stationary plane at a new distance and a gripper-mounted lens vary across setups. Camera rotation follows the gripper even when paddle mounting changes. Simulated exposures average three samples, then add gain, noise, blur, rotation and MJPEG. The setup assumes enough stationary texture, known encoder axes and sufficient motion. No people moving in the background, no wrist-only ball control or hardware validation. [CL1036](../cl1036_dual_clock/README.md) tests independent timing during play.

Run `python -m scripts.continual.wrist_clock`. 45.83 Python CPU seconds excluding Node.
