# CL1538 · Can a level SO-101 reach the long lever?

[Protocol](PROTOCOL.md) · [Geometry](../../scripts/continual/arrival_posture.py) · [Sampled poses](poses.json.gz) · [Lift calculation](../../scripts/continual/arrival_posture_score.py) · [Solutions](results.json) · [Tests](../../tests/test_arrival_posture.py)

**The simulated geometry can nearly realize the extreme moment arms from [CL1537](../cl1537_arrival_skill_lever/README.md). The existing Ready command envelope cannot reach those poses.** Even in this hypothetical setup the speed window fell short on one arm response. [CL1542](../cl1542_arrival_delivery/README.md) found the projected paddle too small for two side-camera detections and much less lift with other dynamics. Keep the current reference. No physical pose, device or benchmark changes.

## Geometry and static gravity

Use the full [TT24 CAD table-edge scene](../../scripts/experimental/tt24_bounce.py) with the stock SO-101 camera assembly, jaw and 115 g paddle. Assemble the rigid grasp at each pose. On a 5° shoulder and elbow grid solve the wrist pitch to level the paddle at fixed roll, and use the original pan and ±30° or ±60°. Keep a full 34 counts inside both model joint and actuator limits. Include Ready itself. Of 5,316 poses, 4,926 passed the [TT29 sampled collision test](../../scripts/experimental/tt29_arm_clearance.py) and level and load criteria. Only two grid points were inside the existing Ready envelope. This coarse grid gives no exhaustive local bound.

Use the grip Jacobian at the paddle center for each of the three moment arms. Add the free paddle's gravitational moment at its center of mass to the stationary arm's bias torque. The maximum sum of lever lengths in the visible grid used modeled shoulder, elbow and wrist pitch coordinates of 75°, −75° and 0°, with a nominal .023° face error. These are simulator coordinates at **hypothetical new references**, outside the current 34-count range. The geometric comparison is separate from actual grip tilt and calibration.

| Quantity | Ready | Selected posture |
|---|---:|---:|
| Shoulder / elbow / wrist arms, mm | 281 / 309 / 238 | 489 / 373 / 238 |
| Static shoulder torque magnitude, Nm | .532 | 1.522 |
| Largest static fraction of modeled 3.35 Nm cap | .205 | .454 |

The center dropped 220 mm from Ready. The unrotated long posture cropped the face in all four side views. Turning away from the lens by 30° or 60° moved the center by 257 or 448 mm laterally. Both selected straight joint-space interpolations, 105 samples each, passed the unchanged 3 mm penetration tolerance. No checked pair came within the 10 mm reporting horizon. This static test omits dynamics, rig collisions outside the model, hands, wiring and any real permission to move.

## Framing and repeatability

Capture the first CL1519 lens pair in each room before world creation. Use the fixed side lens relative to the original face center and the moving wrist at a level face. Require both 64-point rims and the full 40 mm ball silhouette at 66 mm forward offset, 26 mm height at contact, 235 mm at rest above the face center and the apex of the chosen period. The wrist projection passed throughout. Visibility here means inside the frame only.

For each period and setup, select the largest sum of visible center arms, breaking ties by proximity to Ready. Keep the original filters, center flex, offset and cyclic motion limits from CL1537, including both position envelopes around the hypothetical reference. Test every sampled phase and the minimum through ±½ exchange about it. Check the point maximum independently by allowing the extrema of each visible moment arm separately, a convex upper bound on this grid. The selected pose matched it within 5 × 10⁻¹⁵ m/s on all 52 cases.

| Prefix | Pan change | Side face fits | Full projection at best period | Period at 30 Hz | Required mm/s | Exact / window as % required |
|---|---:|---:|---:|---:|---:|---:|
| 151901 | −30° | 2,443 | 2,154 | 14 | 537 | 112.5 / 108.0 |
| 151910 | −60° | 1,664 | 1,301 | 17 | 652 | 110.6 / 107.3 |
| 151919 | −30° | 2,415 | 2,258 | 13 | 499 | 118.1 / 111.0 |
| 151928 | −60° | 1,888 | 1,521 | 17 | 652 | 102.0 / 98.0 |

Only 151919 cleared the window by 12 exchanges. The best periods assume 230–394 mm rise and already established steady vibrations. A single drop does not initialize that state. Continuous-valued commands are relaxed, the response was not identified at this posture, and neither timing nor positioning the ball near the edge is solved.

## Reproduction

Use the project environment with MuJoCo, OpenCV, Node and SciPy, the original assets, one numerical thread and no generated CL1538 files in a disposable checkout. Geometry used 26.17 CPU seconds including children, lift 46.31, 72.48 combined. An earlier geometry pass failed on a sphere enclosing the lens. Those projections are now rejected and covered by a test. Cost excludes that failed run, inspections and tests. Rebuilding changes timing fields and dependent hashes.

```sh
.venv/bin/python -m scripts.continual.arrival_posture
.venv/bin/python -m scripts.continual.arrival_posture_score
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_arrival_posture.py
```
