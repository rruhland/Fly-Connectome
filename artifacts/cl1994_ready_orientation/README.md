# CL1994 · Is blade orientation visible at Ready?

**A single unoccupied side image resolved the simulated tilt when the camera was level. Two images identified grip changes across some camera movements. Absolute tilt still needed a reliable reference.** In eight independent counterexamples a 5° change of blade tilt produced identical decoded pixels in both views. Allowing a change in lens mounts and wall angle along with the tool made both interpretations possible. These scenes had a fixed blade center and no visible robot body.

[Plan](PROTOCOL.md) · [Geometry](DESIGN.md) · [Practice](PRACTICE.md) · [Wrist](RIM.md) · [Held comparisons](CHALLENGE.md) · [Delivery check](DELIVERY.md) · [Summary](summary.json) · [Tests](../../tests/test_ready_orientation.py)

## An observation for practice

Use [estimate(frames, blade, images)](../../scripts/continual/ready_orientation.py) with the first CL1965 batch, measured side blade and an earlier unoccupied Ready exposure. The result carries tilt in radians, an assumed standard deviation and a presence flag. Positive points toward the tip as in the field court. Missing evidence returns zero, .25 and false. The 0.007 radian uncertainty on success assumes a stationary, level side mount. The estimator recovers the normal of a projected circular face from the measured ellipse and an approximate focal length. It does not evaluate release, clearance or permissions.

* Across 160 simulated practice runs the mean absolute error was 0.097°. The [training sampler](../../scripts/continual/ready_orientation_train.py) draws only from this practice distribution.
* The [one-frame simulator helper](../../scripts/continual/ready_orientation_practice.py) and the full MJPG path gave identical empty side pixels and times on all 72 checks across 12 new setups, both CL1958 optics and three true angles. All 72 callback readings were within 1°, with mean error 0.085° versus 1.48° for the ellipse angle and 0.58° after subtracting a fixed practice bias. Median callback CPU was 4.78 ms, 95th percentile 5.49 ms and maximum 24.88 ms, excluding generation and initial blade registration.

## Unknown installations

Each row reuses 28 new settings with −4°, 0° and +4° tilt. Entries show mean absolute error in degrees across **all 84**, predicting zero on missing evidence. Parentheses count usable readings. The always-zero baseline scores 2.67°. The scene cue requires several mutually consistent edges outside the face. The wrist estimate also uses the apparent offset of the underside, assuming a 12 mm rim and 76 mm radius. Combining views accepts a single available view and rejects disagreement.

| Scene | Ellipse | Fixed bias | Assume level | Side with edges | Wrist with rim | Combined |
|---|---:|---:|---:|---:|---:|---:|
| Level, no uprights | 1.50 | 1.35 | 0.12 (84) | 2.67 (0) | 2.67 (0) | 2.67 (0) |
| Rolled, no uprights | 4.14 | 4.53 | 4.07 (84) | 2.67 (0) | 2.67 (0) | 2.67 (0) |
| Upright panels | 4.14 | 4.54 | 4.08 (84) | 0.12 (84) | 1.17 (72) | 0.14 (84) |
| With simulated SO-101 housing | 4.15 | 4.54 | 4.09 (84) | 0.12 (84) | 1.17 (72) | 0.14 (84) |
| All panels slanted 4° | 4.15 | 4.55 | 4.09 (84) | 4.03 (84) | 3.87 (73) | 4.04 (84) |
| Rim 9 or 15 mm | 4.16 | 4.56 | 4.08 (84) | 0.14 (84) | 5.73 (29) | 1.06 (55) |
| Wrist moves with blade | 4.14 | 4.54 | 4.08 (84) | 0.12 (84) | 1.13 (73) | 0.14 (84) |

The level assumption was off by over 2° at zero tilt in 23 of 28 rolled texture cases. The edge estimate did this in all 28 slanted cases, even with the second camera. Agreement cannot protect against a common false reference. On upright panels the wrist improved from 3.44° without the rim to 1.17° with it, missing both the 90% coverage and 1° error targets. The assumed uncertainty is conditional and cannot bound errors outside each method's assumptions.

## Relative change across two unoccupied images

Use 44 earlier simulated CL807 preparation endpoints, including 11 stationary cases. Median translation was 6.86 mm, maximum 15.18 mm. Read the two settled images with new exposure noise. The side method subtracts the change in pitch measured by encoders and optionally registers background motion. The wrist method uses a lens fixed to the gripper independently of grip angle, except on the final row. Errors are degrees of **change** with zero change on missing evidence. Half the backgrounds have no verticals.

| Change | Side | Registered side | Wrist | Combined |
|---|---:|---:|---:|---:|
| No slip | 0.07 | 0.07 (44) | 0.01 (44) | 0.03 (44) |
| Grip slips 3° | 0.11 | 0.11 (44) | 0.07 (44) | 0.05 (44) |
| Slip plus side roll | 4.02 | 0.10 (44) | 0.07 (44) | 0.05 (44) |
| Slip plus wrist pitch | 0.11 | 0.11 (44) | 3.85 (41) | 2.80 (3) |
| Both mounts bumped, no slip | 4.00 | 0.07 (44) | 3.85 (43) | 0.00 (1) |
| Mount shifts conceal slip | 2.93 | 0.11 (44) | 2.97 (43) | 2.90 (2) |
| Full reinstallation with slip | 5.46 | 0.76 (35) | 4.39 (44) | 2.88 (21) |
| Lens tied to slipping blade | 0.11 | 0.11 (44) | 3.00 (44) | 3.00 (0) |

With an exact initial reference these change errors also describe final absolute error. Without one, interpreting the wrist change as absolute on ordinary slips gave 1.71° error, with 30 of 44 above 2°. Using an initial side edge reference plus wrist change gave 1.86° on all offers with 22 absent references. A stationary camera with overlapping background supports relative updates. A changed wrist mount or blade-attached wrist breaks the assumption that the camera measures changes in grip.

In separate passive CL1953 physics trials all 12 triples shared identical empty side images at −25, zero and +25 rad/s ball spin. Median first-to-second tip displacement was +48.1, +1.9 and −45.0 mm. The blade alone cannot distinguish these outcomes. No angle observer here has been shown to improve powered bounces. The public Desk 65 extract lacks the native empty images and ellipse tensor to verify these errors. Use this as a conditional training observation in simulation only.

## Reproduction

Check `sha256sum -c artifacts/cl1994_ready_orientation/files.sha256` from the repository root. Use [reproduce.sh](reproduce.sh) in a separate checkout without the six CL1994 measurement archives or summary. Timings and their hashes vary across runs. The [sensor](sensor.sha256), [challenge](lock.sha256) and [delivery](delivery.sha256) locks record the original checkpoints. The [scorer](../../scripts/continual/ready_orientation_report.py) rebuilds counts and uncertainties from the saved measurements. Recorded measurement and scoring CPU totaled 269.97 s on CPU 3, excluding startup, compilation, early exploration and tests. The 42 observer and camera tests passed. No hardware access or operating changes.
