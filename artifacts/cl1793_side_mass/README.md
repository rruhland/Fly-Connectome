# CL1793 · Apparent ball area distinguishes a change in depth on the original images

A 40 mm shift along world X barely moves the ball across this side camera. The fraction of the image covered by the ball changes with distance. Keep the [CL1792](../cl1792_side_mix/README.md) center and streak checks. Require a measured radius within .75 pixels of the expected radius using the square root of integrated color area. Compare the held radius with the median of earlier moving observations that agreed with a delivered ordinary detection. A recovery never supplies a lesson.

[Replay](../../scripts/continual/side_mass_images.py) · [Comparison](../../scripts/continual/side_mass_score.py) · [Active follow-up](../cl1794_side_play/README.md)

| Passive fit | Correct on six primary losses | Shifted impostors accepted there out of 12 | Correct on two later losses | Shifted impostors accepted across all 72 drop exposures |
|---|---:|---:|---:|---:|
| Center and motion | 6 | 12 | 2 | 92 |
| Area from resting radius | 6 | 0 | 1 | 16 |
| Area from motion | 6 | 0 | 2 | 2 |

Each of the eight loss decisions had just one prior area lesson. The moving check still accepted closer substitutes on frames with ordinary marks at 178410 and 178418. None of these area tests establish physical identity. All held controls, empty and stationary alternatives stayed negative. The first test setup missed an existing wrapper on the camera and failed a reproduction assertion. Installing the observer inside the existing optical context reproduced the complete original gameplay, every challenge forecast and all genuine mixed-color measurements before grading. Recorded CPU 132.66 s. Both size checks qualified only for a limited simulation. The [camera-response challenge](../cl1795_side_realism/README.md) later failed.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/side_mass.py) · [Tests](../../tests/test_side_mass.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.side_mass_images 0 28
.venv/bin/python -m scripts.continual.side_mass_score
.venv/bin/python -m pytest -q tests/test_side_mass.py
```
