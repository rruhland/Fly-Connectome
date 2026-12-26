# CL1187 · What was the arm doing when the ball looked low?

[Protocol](PROTOCOL.md) · [Offline tool](../../scripts/continual/low_pose.py) · [Analysis](../../scripts/continual/low_pose_score.py) · [Results](results.json) · [Tests](../../tests/test_low_pose.py)

The [published Desk 65 traces](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) include eight optical activations. At the first visible low, with 40 ms between exposure and frame stamp, median absolute change in the sum of three encoder angles was .38°. The latest selected reference had moved 4.00° from the same starting pose. Median absolute paired difference 3.61°. The second low gave 4.27°, 5.84° and 1.17° respectively. These logs describe Reactive 8. Camera delays are assumptions. No measured impact or grip angle is available.

## Review a recording

From the repository root run with Python 3.12. The command reads two saved CSVs in Desk 65 format, aligns activation IDs and checks that nonnegative optical read times appear in the motor recording. No connection to a motor or camera. An omitted folder reads the published Git objects if available locally.

```sh
python -m scripts.continual.low_pose path/to/desk65
python -m scripts.continual.low_pose path/to/desk65 --json
```

A local minimum requires two neighboring marks at most 85 ms away and a gap under 3.8 held ball radii. Subtract 20, 40 and 60 ms from the frame time, interpolate encoders, and compare with the target selected strictly before each moment. The range extends from halfway to the preceding mark at 60 ms lag to halfway to the next at 20 ms. Include all intervening readings. This sensitivity range is not a statistical interval. An incomplete range or question mark indicates insufficient recorded time. Activation 57 lacks the earliest sample.

| History | First lows / offers | Median pitch change at first / second low ° | Median range width first / second ° |
|---|---:|---:|---:|
| Desk 65 | 8 / 8 activations | .38 / 4.27 | 1.03 / .51 |
| CL1184 full | 30 / 32 | .32 / .80 | 1.00 / 2.46 |
| CL1183 range | 29 / 32 | .36 / .91 | .85 / 1.72 |

Only complete brackets contribute to widths. In simulation, estimate the change at the actual first contact, using interpolated encoders at the collision time for grading only. Mean absolute error with no motion, [CL1185 optical forecast](../cl1185_pose_attribution/README.md) and the 40 ms low estimate was .311°, .166° and .174° for full on 30 matched contacts and .377°, .126° and .195° for range on 29. On this measure the first approach has similar absolute motion to the archive. The large second-low difference deserves attention. Controllers and physical setups both differ, so this does not isolate motor dynamics.

Run `python -m scripts.continual.low_pose_score` to reproduce. Python CPU 1.33 seconds.
