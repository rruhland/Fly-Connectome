# CL1230 · Measure a bounce when the camera missed the release

[Simulated example](late.mp4) · [Instructions](../../docs/reconstruction/BOUNCE_CHECKS.md#when-the-ball-enters-the-frame-mid-fall) · [Tool](../../scripts/continual/partial_view.py) · [Protocol](PROTOCOL.md) · [Evaluation](../../scripts/continual/partial_view_score.py) · [Results](results.json) · [Tests](../../tests/test_partial_view.py)

**Eight extra estimates on 38 simulated stationary-paddle recordings.** The camera can miss the release entirely if enough of the descent and first rebound remain visible. Use only on clips known independently to have a still paddle and camera. No motion, readiness decision or automatic calibration.

Keep [CL1225](../cl1225_passive_view/README.md) when a five-frame hold is visible. When it is missing, use the apparent radius of a 152 mm blade to estimate the image size of a 40 mm ball. Fit a quadratic to four to seven descending positions before the visible low. Its vertex estimates the height a ball would have fallen from at rest, given that approach speed. Take the square root of the observed peak height divided by that equivalent height. Both are relative to the projected contact plane. This assumes nearly constant scale and gravity, adequate timing, little spin and a fairly level paddle. The result is an apparent vertical ratio. Even the incoming height is reconstructed after the low, so peak errors here measure replay estimates with past experience, without proving a live deadline.

| [CL1226](../cl1226_passive_challenge/README.md) stationary cases | Held-height only | Added fall fit, uniform spacing | Added fall fit, timestamps | Median absolute error with timestamps |
|---|---:|---:|---:|---:|
| Original | 13/21 | 13/21 | 13/21 | .030 |
| Additional | 5/17 | 12/17 | 13/17 | .025 |

The additional set cleared the 75% coverage goal with timestamps, the original set fell short. Lateral displacement, unclear motion and tracking gaps remain. No estimates on 28 holds. **30 of 186 activated clips also returned estimates**, so a number cannot establish a stationary paddle. These comparisons use normal restitution as the reference, which can differ from vertical rebound.

## Partial camera views

Start each clip about 400 ms into a new CL1225-style simulation, after release. All 48 drops across twelve cameras used the fall fit. Median absolute error .016, worst .036 against simulated vertical ratio. No estimates on 12 holds and 12 misses. These clips have regular sampling at 25–40 fps. The saved compressed example produced .642 at a nominal .66.

Each camera saw a new response at drop three. On that surprise drop, using the last observation increased mean absolute peak error from 1.12 to 1.99 ball radii. On the next drop it reduced error from 1.18 to .065, compared with 1.44 using all previous clips. Recent history can recover quickly and can also be wrong immediately after an unseen change.

Run `python -m scripts.continual.partial_view_score` with the simulation dependencies and FFmpeg. Python CPU 37.45 s excluding FFmpeg. See the instructions for the lighter standalone review.
