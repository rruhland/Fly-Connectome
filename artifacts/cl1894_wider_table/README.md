# CL1894 · A wider field on the side camera

**Four of eight missed starts returned. Two led to powered lifts.** All three previous pairs survived. The [re-aiming experiment](../cl1898_aim_margin/README.md) keeps the original lens.

Use the high, +80 mm [CL1891](../cl1891_release_coverage/README.md) histories. Multiply the focal length of the fixed side lens by .86. Same 640 × 480 sensor, physical setup, wrist attachment, response, noise, gain and control law. Include calibration and new closed-loop views. Verify preparation equality, independently reissue movements and check contacts, expiry, all controls and 13 timing grades in the [scoring code](../../scripts/continual/wider_table_score.py). No real lens measurements or calibration claim.

| Fixed camera | Paired held frames | Starts | Powers 45 / 50 mm | Timing floors | Openings / pairs |
|---|---:|---:|---:|---:|---:|
| Original | 208 / 342 | 14 | 9 / 7 | 8 / 7 | 6 / 3 |
| Wider | 263 / 342 | 18 | 11 / 9 | 10 / 9 | 8 / 3 |

All 24 count. Median zero, no triples, no false starts on four holds. Recovered 188402, 03, 19 and 20. Gains on 03 and 20, still +1 after best history omission. Four early attempts at activation were still missing among the original eight. The number of observable paired lows increased from 11 to 16. Median actual time left after first confirmation 138 vs 137 ms on those different sets.

For the 14 jointly active drops over 10.73 seconds, measured / commanded rapid turns 9 / 12 → 10 / 11. Measured speed 20.03 → 19.81 degrees per second and jerk per speed 415 → 423. Mean matched 500 ms travel .686 → .763°. The setup choice changed motion as well as visibility. CPU 134.75 s generation and 56.56 s verification.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/wider_table.py) · [Tests](../../tests/test_wider_table.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.wider_table 0
.venv/bin/python -m scripts.continual.wider_table 1
.venv/bin/python -m scripts.continual.wider_table_score
.venv/bin/python -m pytest -q tests/test_wider_table.py
```
