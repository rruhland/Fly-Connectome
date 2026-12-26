# CL1129 · A visible arc can calibrate the side camera

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/image_shear.py) · [Results](results.json) · [Tests](../../tests/test_changed_ball.py)

Use the two low points of a completed flight to subtract constant horizontal speed and vertical drift. Fit the horizontal deviation from the straight line as a multiple of the vertical deviation. Accumulate the two sums needed for least squares, separately on each desk. Use only earlier flights when correcting the velocity inferred from the two rising marks in [CL1127](../cl1127_return_track/README.md). A tilted image axis produces such a coupling, as can perspective, tracking errors and paddle motion. This is an apparent correction in image space.

| Later mean absolute horizontal error in ball radii | n | Uncorrected | CL1127 online | First arc only | Updating arcs |
|---|---:|---:|---:|---:|---:|
| Recorded Desk 65 | 7 | .834 | 1.101 | 1.012 | .608 |
| CL1094 | 28 | 1.104 | .329 | .325 | .283 |
| CL1096 | 22 | 1.436 | .522 | .379 | .379 |
| CL1124 | 17 | 1.215 | .342 | .460 | .466 |
| CL1128 | 21 | 1.214 | .498 | .331 | .335 |

All eight recorded activations and 32, 26, 21 and 25 of 32 simulated offers respectively had a scored return. On the recording, the advantage over each comparator survived dropping the most favorable release. The large overshoot on 54 shrank from a forecast of 6.28 in CL1127 to 4.00 against an observed 2.81. First recorded error stayed 1.07. The seven later observations are exploratory evidence from a previously examined recording.

The correction also beat raw projection on every panel when artificially adding ±.15 of the vertical gap to horizontal offset. This does not cover actual camera remounts or lost visibility. Continued updates help on Desk 65 and CL1094. Other simulations tied closely with keeping a single slope and CL1124 favored the older regression. See [CL1130](../cl1130_arc_axis/README.md) for a working streaming replay and control test, and [CL1131](../cl1131_fall_axis/README.md) for camera changes.

Run `python -m scripts.continual.image_shear` with the published real-bouncing commit available locally. Python CPU 2.67 s.
