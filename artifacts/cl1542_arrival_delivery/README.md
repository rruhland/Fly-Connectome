# CL1542 · Extra reach depends on flex and a usable side image

[Protocol](PROTOCOL.md) · [Delivery study](../../scripts/continual/arrival_posture_delivery.py) · [Results](results.json) · [Level challenge](FOLLOWUP.md) · [Solver](../../scripts/continual/arrival_posture_level.py) · [Levels](level.json) · [Pan challenge](PAN.md) · [Scan](../../scripts/continual/arrival_posture_pan.py) · [Pan records](pan.json) · [Tests](../../tests/test_arrival_posture_delivery.py)

**Keep the existing setup.** [CL1538](../cl1538_arrival_posture/README.md) found a near-horizontal simulated pose with considerable reach. Its apparent ability to sustain weak returns required favorable flex. Even with ample room in the image, two side views failed to register the paddle. These are simulated movement and static image tests. There was no new camera recording, hardware command or ball score.

## In frame but unrecognized

Use the selected period and pose in each of four first-offer camera pairs from CL1519. Use the [existing isolated MJPG renderer](../../scripts/continual/desk_cameras.py), its default sensor and background, and the [offline image operators](../../scripts/continual/desk_marks.py). Check empty, held, low and apex views as independent stationary frames. Hold and launch use a 66 mm forward offset, 10 mm from the edge. No moving hands, setup-specific clutter, occlusion rendering, exposure streaks or live permission checks. A separate central ray from each side camera to each virtual ball met no earlier CAD obstacle.

Both cameras found the ball at all three positions in every selected pose. At original Ready the side missed the apex in three rooms. Both views found the stationary paddle at Ready in all four. At the longer pose the wrist still found it in all four. Side empty-image radii were 51, missing, 51 and missing pixels.

**Could a finer pan adjustment fix it?** Check 131 one-degree offsets at the same long posture and that setup's selected period. Count full blade and ball projection first. Then require side face detections empty and held, plus the held ball. Only the stationary simulated screen was repeated.

| Prefix | Geometrically visible pans | Passing pans | Widest projected top face, px |
|---|---:|---:|---:|
| 151901 | 54 | 28 | 134.0 |
| 151910 | 22 | 0 | 90.3 |
| 151919 | 58 | 31 | 141.4 |
| 151928 | 27 | 0 | 87.3 |

The empty face detector requires a fitted horizontal radius of at least 46 px. In the two failed rooms even the widest geometrically complete top was narrower than 92 px before rasterization. The [test](../../tests/test_arrival_posture_delivery.py) reconstructs those widths. The closest passing pans in the other rooms passed static sampled preparation. Intermediate angles, other poses and other camera setups remain open.

## What the original motion delivers

Use the CL1538 half-read solution at its selected period. Compare the exact 30 Hz read changes with piecewise linear interpolation, then substitute a response estimated by [CL1194](../cl1194_arm_profile/README.md) from the public Desk 65 activation logs. Carry its table prior through 41–50 and then 51–58, using measured and issued increments. Mean absolute one-read error during 51–58 was .08688° over 197 intervals, median 33.32 ms. Those recordings cannot identify sub-read velocities, location-dependent loads or high-amplitude periodic response. Applying their joint filters to each simulated rig is a stress test.

Values are minimum speed in the original ±½-read window as a percentage of the required .62 speed. Last column instead allows a new waveform and phase at the same period with the final encoder estimate and no flex.

| Prefix | Required mm/s | Original | Sampled interpolation | Through 50 + flex | Through 58 + flex | Through 58 rigid optimum |
|---|---:|---:|---:|---:|---:|---:|
| 151901 | 537 | 108.0 | 107.6 | 119.8 | 121.9 | 74.4 |
| 151910 | 652 | 107.3 | 107.0 | 91.7 | 88.2 | 62.6 |
| 151919 | 499 | 111.0 | 110.5 | 125.3 | 127.9 | 77.3 |
| 151928 | 652 | 98.0 | 97.7 | 83.9 | 80.6 | 62.6 |

**Favorable counterargument.** With the original simulated center flex, optimize a common movement and phase within each setup for all three response estimates. Require the predicted sum of pitch changes to remain within 1° of level throughout that window. Minimum delivered speeds were 576, 657, 553 and 585 mm/s. Three pass the vertical condition, one by less than 5 mm/s. The generous response remains necessary. These are restricted optimization results with real-valued commands. They say nothing about initializing resonance, maintaining contact location or steering the next flight.

## Independent arm replay

Interpolate the CL1538 commanded positions between successive cyclic targets at 480 Hz in the stock full CAD TT24 model, with its own gains, paddle attachment and fixed force caps. No empirical flex added. Initialize at the preceding cyclic target. Keep the ball out of the workspace. Inspect the last two of ten simulated cycles, measuring vertical speed at the offset point and the full face normal. Final cycles agreed in height within 2 × 10⁻¹⁵ m. Minimum checked CAD gap reached the 10 mm reporting horizon throughout.

| Prefix | Original minimum / best rephased window / peak, mm/s | Max tilt in original window | Max axis torque, Nm |
|---|---:|---:|---:|
| 151901 | −319 / 482 / 513 | 8.52° | 2.75 |
| 151910 | −309 / 477 / 488 | 7.34° | 2.96 |
| 151919 | −383 / 466 / 484 | 4.88° | 2.91 |
| 151928 | −265 / 477 / 488 | 8.66° | 2.96 |

At least one sample was descending in every original window. Even the fastest sample fell short. The issued 34-count envelope held. Simulated measured excursions slightly exceeded 34 counts on two trials, up to 34.24. No separate speed-dependent torque derating was applied. Stock TT24 dynamics and command interpolation differ from the fitted apparatus. This is evidence of sensitivity, with no basis for substituting one model as physical truth.

Before considering posture changes, establish the relation between public command increments, encoder movement and actual face motion across multiple frequencies from existing recordings. Distinguish the amplitude and phase of flex from the ordinary joint response. On the current evidence, preserve the practical camera view and test finite strikes separately.

## Reproduce

Use a disposable checkout without generated CL1542 JSON files, CL1538 inputs present, one numerical thread, MuJoCo, OpenCV, SciPy and the pinned read-only real-bouncing git object. CPU including reaped children was 10.74 s for delivery, 6.43 for the level challenge and 18.61 for pan, 35.77 s total before rounding excluding inspections and tests. Timing fields affect dependent hashes.

```sh
.venv/bin/python -m scripts.continual.arrival_posture_delivery
.venv/bin/python -m scripts.continual.arrival_posture_level
.venv/bin/python -m scripts.continual.arrival_posture_pan
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_arrival_posture_delivery.py
```
