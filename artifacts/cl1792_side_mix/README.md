# CL1792 · Blurred side images still contained a measurable ball

**Six of six missing centers were recovered on the second side frame at or after 200 ms. Every 40 mm displacement also passed.** These are passive diagnostics on earlier simulated moving-arm images. Keep the existing detector and expiry.

[Image replay](../../scripts/continual/side_mix_images.py) · [Grading](../../scripts/continual/side_mix_score.py) · [Next check](../cl1793_side_mass/README.md)

A fast orange ball exposes a pixel for only a fraction of the shutter interval. Estimate the resting wall and ball color from five detected images. Use the last two ordinary delivered centers and gravity scaled to the resting radius to restrict the search. Estimate the fraction of each pixel explained by ball color, measure the center of the connected component and require vertical spread consistent with motion. Never pass an extrapolation as a new observation. Current proposals cannot change subsequent forecasts.

Replay 24 [CL1784](../cl1784_travel_play/README.md) ordinary drops and four controls. All original player records, deliberate masks and camera receipts matched. The six natural losses on the second frame occurred after a deliberately withheld first reading. Preserve that absence for the next prediction. For scoring, project the actual exposure samples through the corrected lens and average their centers. The first reproduction attempt failed before recording because the unwrapped renderer omitted cadence shift and roll correction. The final replay requires identical original pixels before rendering each challenge.

| Reader | Correct on six losses | False matches on 12 translated balls | Correct across all 24 second frames |
|---|---:|---:|---:|
| Learned background and color | 6 | 12 | 18 |
| Fixed orange BGR (0,165,255) | 2 | 6 | 12 |
| Uniform gray background | 4 | 8 | 10 |

Median error .00793 resting radii on the six losses. No empty, stationary or held acceptance. The two later losses on 178423 and 178424 were also recovered. A shifted moving ball can look almost identical along the viewing ray. The detector observes an orange object in a region, with no independent identity guarantee. [CL1795](../cl1795_side_realism/README.md) shows that a better fixed-color reference erases the apparent local color advantage, and a plausible camera response breaks the area check. The renderer puts the ball in front of every occluder. These two arm setups shared a camera family. Recorded CPU 147.15 s.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/side_mix.py) · [Tests](../../tests/test_side_mix.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.side_mix_images 0 28
.venv/bin/python -m scripts.continual.side_mix_score
.venv/bin/python -m pytest -q tests/test_side_mix.py
```
