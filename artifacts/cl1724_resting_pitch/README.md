# CL1724 · How much paddle tilt remains at Ready?

**Previous ball flights gave useful pitch readings on a stable setup. The first drop remains difficult.** Across 60 later drops, mean absolute error dropped from 1.008° with the existing estimate plus encoders to .286° with the current face and a learned gravity direction. Remembering the inferred grip instead gives .310° and permits an estimate before starting Ready. A replay using the changed Ready position gained one total hit while losing two openings. Keep it experimental.

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/resting_pitch.py) · [Pre-Ready helper](../../scripts/continual/resting_grip.py) · [Score](../../scripts/continual/resting_pitch_score.py) · [Optical data](results.json.gz) · [Tests](../../tests/test_resting_pitch.py)

## Between offers

Read the saved wrist appearance, ordinary pitch feedback and the raw side ellipse at rest. Restrict current imagery to the initial ten reads ending 200 ms before nominal release. From **prior** records only, identify a visible descent and the arc between the first two lows. Omit the low frames. Within each arc, regress horizontal and vertical image displacements separately on intercept and frame stamp. Regress the horizontal residual on the vertical residual through the origin, pooling supported arcs. This removes unknown constant velocity in the image, with the remaining curvature giving the direction of gravity. Require five marks per arc with at most 85 ms gaps, vertical curvature above .12 held ball radii RMS, plausible apparent acceleration, slope below .28 in magnitude and horizontal residual below .08 radii RMS. Perspective, missing frames, drag and image timing can bias the estimate.

Add the applied image rotation to each measured residual angle. Subtract the median prior gravity direction from today's raw blade angle to obtain the remaining tilt. Alternatively subtract that offer's inferred gravity and encoder pitch from the same offer's blade angle and remember the resulting grip. The latter estimate is available **before** the next preparation. Evaluate residual orientation by adding today's settled encoder pitch. On the 140 practice and transfer records the last preparation encoders match those at the tenth stationary read. Use the existing estimate until a lesson is available. Only 170911 among the 60 later drops needed this fallback. No labels, simulator state, later stamps, or future offers enter either observer.

## Simulated transfer

Check 12 first and 60 later releases plus 12 holds from [CL1693](../cl1693_response_trial/README.md) erase, [CL1705](../cl1705_ready_position_trial/README.md) prior and [CL1709](../cl1709_plant_switch/README.md) prior. These previously inspected campaigns have four repeated camera families each. Grading uses the resting normal computed from measured posture and true mount, matching arcsine of CL1699 parameter 122 on all 24 CL1693 drops within 10⁻⁸ degrees.

| Later estimate | Mean error ° | CL1693 | CL1705 | CL1709 | Right sign ≥.5° /45 |
|---|---:|---:|---:|---:|---:|
| Zero | 1.111 | 1.465 | .674 | 1.194 | 0 |
| Installed plus issued | 1.087 | 1.436 | .636 | 1.190 | 26 |
| Installed plus encoders | 1.008 | 1.232 | .741 | 1.050 | 39 |
| Prior falling-only quadratic | .406 | .403 | .297 | .516 | 40 |
| First supported gravity only | .355 | .366 | .367 | .332 | 45 |
| Continuing gravity | .286 | .268 | .292 | .298 | 45 |
| Continuing with equal slots | .291 | .223 | .301 | .349 | 45 |
| Continuing grip | .310 | .280 | .318 | .332 | 45 |
| Reversed gravity-based pitch | 2.140 | 2.845 | 1.438 | 2.137 | 0 |

Continuing gravity passed the later screen, with mean errors .240–.334° omitting one camera family. It was within .5° on 48/60, versus 9/60 for the installed estimate with encoders. Among 15 mild residuals it got 13 signs, versus 14 for the falling-only control. The +.3° mount left a negative residual from overpreparation. Grip recovered all five later signs there with .469° error versus 1.063° installed. On holds, grip error was .247° and gravity error .237°. These are orientation checks alone.

**No first-offer pass.** Practice ridge fits of remaining error on 48 drops from CL1680 and CL1684 (eight installations). Existing plus encoders gave 1.001° first-offer error. Wrist alone and paired images gave .785° and .793°. Omitting the corresponding camera slot in both practice panels worsened these to 1.128° and 1.274°. The paired fit used side ellipse geometry and held ball offsets in both cameras. It gave .992° error on the three mild firsts versus .408° installed.

## Mechanical diagnostic

[Supplement](REISSUE.md) · [Code](../../scripts/continual/resting_pitch_reissue.py) · [Results](reissue.json.gz). Reissue [CL1699](../cl1699_paired_spin_drive/README.md)'s CL1693 originals and match every contact within 10⁻⁷ SI. The four unchanged first releases contribute five powers and are excluded below. Count consecutive contacts from physical hit two above 50 mm/s and at least 45 mm rise before expiry. Minimum sums per-offer minima over nominal and ±10 ms timing. Median was one throughout.

| Later /20 | Powers | Open / pair / triple | 50 mm | Minimum |
|---|---:|---|---:|---:|
| Original | 23 | 19 / 4 / 0 | 21 | 22 |
| Ready origin from prior grip | 24 | 17 / 7 / 0 | 22 | 23 |
| Reverse the estimated change | 20 | 16 / 3 / 1 | 19 | 19 |
| First accepted grip only | 23 | 17 / 6 / 0 | 21 | 22 |
| True grip for reference | 25 | 18 / 7 / 0 | 23 | 24 |
| Rotate face alone by estimated residual | 25 | 17 / 7 / 1 | 24 | 25 |
| Rotate face alone by true residual | 27 | 18 / 8 / 1 | 26 | 26 |

Use previous completed original records with no feedback from the changed movies. Translate the old movement by the bounded ±11 count reference change. Recompute the static center and normal, retaining the old compliance offset. Clamp translated commands at ±34. Relative and slew bounds still hold. Twelve of 20 trajectories clip and 17 joint samples have larger second differences exceeding four counts. No renewed acceleration or stop protection was applied. This diagnostic cannot establish smoothness or behavioral gains. Estimated origin differences by setup were 0, +1, +1 and −1 powers. The isolated rotation changes the simulated normal without changing the blade center. Neither branch was sent to a motor.

## Camera and grip changes

[Exploratory plan](TRANSFER.md) · [Retrieval](../../scripts/continual/resting_pitch_transfer.py) · [Data](transfer.json.gz). Score **mount angle** before preparation in four additional public simulations with different baselines, some using active calibration. Match stored grip lessons within 3 pixels of the initial wrist blade center and .02 aspect ratio. Use the native fallback for unfamiliar appearances.

| Later offers | Baseline ° | All grip lessons ° | Matched grip ° | Latest if matched ° |
|---|---:|---:|---:|---:|
| CL1148 blade, 28 | .390 | 3.118 | .244 | .288 |
| CL1412 repeat, 28 | 3.682 | 3.406 | .578 | 1.231 |
| CL1412 fresh, 28 | 2.806 | 3.505 | .431 | .998 |
| CL1414 posterior, 28 | 2.829 | .292 | .292 | .366 |

Carrying all lessons gave the wrong sign on all 12 novel grip switches. The wrist match fell back on all 12. On 12 returns to an earlier grip, matched error was .194° and all 12 were within 1°, versus 4/12 with latest only or baseline. On eight external camera shifts, a gravity reference paired with today's ellipse and encoders gave 15.045° error and zero correct signs. Matched grip gave .263°. This exploratory match needs a visible, stable wrist camera. No physical transfer has been established.

## Reproduction

Use one numerical thread and the pinned parent artifacts. The score modules check decompressed bytes by default. Use `--record` only for first creation with outputs absent. Acquisition CPU for the three reports was 1.18, 2.64 and 1.36 seconds. Verification used 4.47 seconds total. Five tests passed in 1.22 CPU seconds. Preliminary inspections took several more seconds. No rendering, hardware or shared settings changes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.resting_pitch_score
.venv/bin/python -m scripts.continual.resting_pitch_reissue
.venv/bin/python -m scripts.continual.resting_pitch_transfer
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_resting_pitch.py
```
