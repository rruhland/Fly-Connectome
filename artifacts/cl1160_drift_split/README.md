# CL1160 · Did lateral drift appear before or after the first visible low?

[Protocol](PROTOCOL.md) · [Log reader](../../scripts/continual/drift_split.py) · [Scoring](../../scripts/continual/drift_split_score.py) · [Results](results.json) · [Tests](../../tests/test_drop_switch.py)

Run `python -m scripts.continual.drift_split` with the [Desk 65 Git object](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) available, or `python -m scripts.continual.drift_split path/to/optical.csv --json` for a local export. Use columns id, read_ms, frame_ms, gap_r and dx_r in the original units. Keep rows ordered and use blank cells for missing marks. The tool reads files only.

The ball's horizontal position relative to the paddle can change both because the ball moves sideways and because vertical motion projects across the image. Fit different horizontal rates and intercepts on either side of the low with one shared coefficient for vertical gap. Use 200 ms before and 120 ms after, limited to the last 100 ms before activation and later samples. Exclude the low. Require at least three available marks on each side. The first low requires a later observation to confirm it. All numbers below are retrospective, in held ball radii per second, positive right.

| Archived activation | Before | After | Change | Change without projection correction |
|---|---:|---:|---:|---:|
| 51 | −2.20 | 11.60 | 13.80 | 12.62 |
| 52 | 4.60 | 11.55 | 6.95 | 12.82 |
| 53 | — | — | Insufficient marks | — |
| 54 | 1.87 | 5.40 | 3.52 | 11.58 |
| 55 | −0.15 | 8.48 | 8.63 | 13.72 |
| 56 | −2.71 | 4.23 | 6.95 | 10.50 |
| 57 | −0.31 | 6.62 | 6.93 | 12.24 |
| 58 | 2.99 | 10.74 | 7.75 | 18.37 |

**The direction after the low was consistent even when the approach direction varied.** The two paired recordings 51 and 52 have almost identical positive rates after the low. A memory of the dropper alone may miss the repeated shift. Camera geometry, motion of the paddle reference and ball tracking also affect this reading. It cannot identify the contact time or diagnose a grip error.

## Test against simulated motion

On [CL1159](../cl1159_drop_switch/README.md) each controller had 31 scored drops of 32. Mean absolute velocity errors use the nominal 20 mm radius. Each cell gives simple then corrected. Replaying with ±0.15 extra horizontal shift per unit of vertical gap preserved adjusted estimates within 1e−8.

| Controller | Incoming | Outgoing | Change |
|---|---:|---:|---:|
| Narrow | 1.21 → .37 | 1.81 → 1.81 | 2.63 → 1.84 |
| Wide | .75 → .33 | 1.48 → 1.67 | 1.69 → 1.69 |
| Wide with memory | 1.02 → .37 | 1.70 → 1.83 | 2.28 → 1.94 |
| Motor frozen after setup | .91 → .32 | 1.40 → 1.45 | 1.89 → 1.45 |

Incoming direction agreement improved from 28 to 31 on every history set. The outgoing rate was slightly worse even on narrow before rounding. Wide missed the declared change criterion by .002 radii/s. Keep the change estimator diagnostic only. No controller adjustment. See [CL1162](../cl1162_camera_margin/README.md) for the cost of waiting for more images.

Run `python -m scripts.continual.drift_split_score`. Python CPU 0.86 seconds.
