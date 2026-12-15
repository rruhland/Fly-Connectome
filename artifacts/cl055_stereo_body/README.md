# CL055 · The arm locates its blade after moving to the stand

[Protocol](PROTOCOL.md) · [RGB capture](../../scripts/continual/stereo_capture.py) · [Fit and audit](../../scripts/continual/stereo_body.py) · [Per-frame observations and scored gaps](results.json) · [Tests](../../tests/test_stereo_body.py)

**Median signed-gap vector error on nine noncontacts fell from 48.2 to 9.2 mm.** Stereo registration beat the earlier reward-based estimate in both halves, with 9.23 vs 54.21 mm on the first five noncontacts and 9.37 vs 44.31 mm on the remaining four. For meaningful offsets (at least 25 mm), estimated signs agreed with 7/7 lateral, 5/6 depth and 9/9 vertical signs. These are the same small, directionally imbalanced CL054 development cases. The comparison supplies a measurement after a shot. No action changed.

On the first six TT2290 relative online clamp games, fit two pinhole cameras from public intrinsics, red paddle image centroids and TT1065 encoder-to-blade estimates. The earlier TT1065 map was trained on marked practice. All new frames used the unmarked racket. Both rotations and translations were fitted from 198 earlier image pairs using a linear initialization, then rigid reprojection with a robust loss. No simulator extrinsics, depth or pose labels entered the fit. The fixed cameras stayed in place between fixtures.

On the twelve CL048 stand games, triangulate the blade center, subtract the earlier body estimate from simultaneous joints and keep a componentwise median translation. Update every eight controls with full external stereo views, extra sensing compared with the original ball tracker. 460/468 pairs passed detection and reprojection checks. The first accepted pair gave a shift of (+0.1, −126.5, −62.4) mm. The known fixture displacement for grading was (0, −130, −60) mm. Each movement uses registration available strictly before its first control. No cross-panel launch reuse. Captures verify native score, events and placement digests on 5,255 control steps across both fixtures.

| Registration | Later image poses | Moving subset | Miss gap, 9 | Contact gap, 12 |
|---|---:|---:|---:|---:|
| Running median | 2.25 | 2.87 | 9.23 | 82.80 |
| First pair | 2.12 | 3.11 | 10.73 | 84.34 |
| Freeze after game one | 2.42 | 2.93 | 9.00 | 82.54 |
| Latest | 2.60 | 3.40 | 8.69 | 83.11 |
| Reset per game | 2.27 | 2.87 | 9.23 | 82.81 |
| No shift | 140.15 | 140.67 | 66.65 | 85.77 |
| Reward calibration CL054 | — | — | 48.23 | 76.40 |
| Known translation | — | — | 8.02 | 80.68 |

All columns are median 3D errors in millimeters. Location predictions use current encoders and prior registration before the current image, scored at 437 frames after game one. The descriptive moving subset uses 268 samples more than 5 mm from the previous sampled pose within the point. The sensor criterion passed. Continued registration failed its advantage requirement. A single image pair can be enough for a fixed mount. Large errors on contact remain, as optical tracking can extrapolate beyond impact. [CL056](../cl056_pass_feedback/PROTOCOL.md) tests how to avoid updating from ambiguous passes.

Capture CPU was 36.94 seconds for prior games and 52.50 for stand games including replays. Analysis took 2.11 seconds. RGB hashes, three sample pairs per fixture, red masks, encoder sequences and intrinsics are stored. Regenerating captures changes timing metadata.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional recapture
# .venv/bin/python -m scripts.continual.stereo_capture prior
# .venv/bin/python -m scripts.continual.stereo_capture test
.venv/bin/python -m scripts.continual.stereo_body
.venv/bin/python -m pytest -q tests/test_stereo_body.py
```
