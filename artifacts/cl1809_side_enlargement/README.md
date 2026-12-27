# CL1809 · Color response changed apparent size in the right direction

**The stronger chroma setting cut early radius error from .417 to .225 on the original view, and from .427 to .244 after moving the camera.** It reproduced zero of the twelve oversized marks from the physical arm. Preserve the original simulator and explicit size stress. The experiment identifies a useful camera variation, with no basis for assuming a specific camera profile on hardware.

![Radius estimates for the eight recorded activations overlaid with the same traces rendered at three settings](radius.png)

[Plot source](../../scripts/continual/side_enlargement_plot.py) · [Physical opportunity check](../cl1803_desk_evidence/README.md) · [Earlier rolling shutter comparison](../cl1708_row_exposure/README.md)

## What changed

Reconstructed every side exposure in the prefix and first 150 ms for Desk 65 activations 51–58. The detector, lens, hand, paddle, sample times, MJPG encoding and original blurred arm trajectory stay fixed within a mount. Reproduce the earlier render pixel for pixel for the ordinary setting. Try a dim backdrop, multiply the difference of each channel from luminance by 1.8, or both. For each setting, optionally place two fingertips across the outer edges of the ball in the five simulated reference images only. Only those pixels change between grip conditions. Preserve the tracker's history afterward. The recorded data have normalized coordinates and radii. They cannot show the actual scene or reveal the camera's image processing.

Mean absolute errors in units of the held radius. Average within activation and then across the eight. The earlier comparison uses preactivation frames after the synthetic pause. The count column asks whether the estimated radius exceeded its held value at all on the original mount. In the recordings, 38 of 39 did.

| Camera simulation | Early 51–54 | Early 55–58 | All | Moved | Earlier / moved earlier | Larger of 39 |
|---|---:|---:|---:|---:|---:|---:|
| Original | .464 | .371 | .417 | .427 | .057 / .058 | 0 |
| Dim | .436 | .352 | .394 | .405 | .056 / .057 | 0 |
| Stronger color | .247 | .202 | .225 | .244 | .063 / .063 | 39 |
| Dim and stronger color | .320 | .268 | .294 | .311 | .060 / .061 | 30 |
| Original with fingertips | .342 | .241 | .292 | .298 | .183 / .186 | 31 |
| Stronger color with fingertips | .153 | .128 | .141 | .154 | .204 / .205 | 39 |

All 39 genuine centers passed the half-radius test at every setting. All twelve size disagreements remained at every setting. This comparison uses image centers against projected tracks derived from the public measurements. It cannot verify that the original arm saw the right centers. Hiding part of the held reference shifted earlier readings upward too far. An explanation based on that bias alone conflicts with the preactivation observations. No study arm passed the specified criteria. No change to physical settings or validation limits. CPU 33.95 seconds.

## Cancel the held reference

A later reading divided by the first public size within the same activation cancels any constant reference. On the twelve challenges this was **1.593–1.743, median 1.664** on the arm vs **at most 1.181** across both mounts and all simulation settings. [Ready](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_desk.py#L110-L118) uses a quiet pair and clamps the scale relative to the blade. CL711 uses five unconstrained simulated marks. Changing that denominator cannot explain the observed growth.

The [ordinary ellipse rule](../../scripts/continual/desk_marks.py) requires the minor axis to exceed .57 of the major axis. The radius uses their geometric mean. If both marks came from this rule and registration scale stayed constant, the minor axis must have grown by at least 1.593 × √.57, about **20%**. Alternative tracker branches and changing registration remain possible. This bound does not identify which operator produced the real marks. Test whether finger shadows during the first visible exposures suppress the estimated width, and use the local [registration mapping](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_scene.py#L18-L35) with saved transforms to separate raw from registered growth where available. The public extract does not include those transforms.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/side_enlargement.py) · [Tests](../../tests/test_side_enlargement.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.side_enlargement
.venv/bin/python -m scripts.continual.side_enlargement_plot
.venv/bin/python -m pytest -q tests/test_side_enlargement.py
```
