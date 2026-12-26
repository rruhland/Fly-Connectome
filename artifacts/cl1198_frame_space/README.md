# CL1198 · One picture of the paddle before motion

[Protocol](PROTOCOL.md) · [Image check](../../scripts/continual/frame_space.py) · [Simulation](../../scripts/continual/frame_space_score.py) · [Results](results.json) · [Tests](../../tests/test_frame_space.py)

On a 640 × 480 still, locate the dark paddle face and red rim with the same detector as the archived real setup. Aim to place the lower edge of the face at row 420 with ten pixels tolerance. Express the required shift as an approximate pitch change using 540 px focal length. The simulated operator makes a single change with ±.55° error. No wrist, arm or ball information is used to choose the adjustment.

| External view | Setups changed | Face detected / 128 | Ball with upper margin / 128 | Both hand edges and marks / 128 | Both heights / 64 |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 114 | 88 | 69 | 16 |
| Always aim up 5° | 64 | 90 | 106 | 64 | 19 |
| Image advice | 50 | 114 | 115 | 93 | 36 |

Simulated independent placements, varying camera pose, focal length, gain, grip and JPEG quality. Score the two held heights 230 and 333 mm separately using a new stationary image for each, then require both. The blade was missing in seven initial views and the tool abstained. These cases remain in the denominator. A fixed upward change often lost the paddle. Image advice gained 23 complete setups and lost three compared to unchanged. All three losses followed a downward recommendation and lost the high ball. Against the fixed change the advice gained 17 and lost none. [CL1200](../cl1200_frame_fit/README.md) tests whether estimating the distance as well improves that tradeoff.

[Sample before](1-before.png) · [Sample after](1-after.png) · [Actual simulated play](../cl1199_frame_play/README.md). No release, synchronization or safety decision. Run `python -m scripts.continual.frame_space_score`. Python CPU 13.61 s.
