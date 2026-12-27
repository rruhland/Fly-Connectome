# CL1708 · Can rolling shutter explain the real camera failures?

**Neither scan direction explained the size or wrist visibility mismatch.** In the first 150 ms the public side camera reported a ball larger than its held size on 38 of 39 marks. The raw simulated camera did so on zero of 39 under each of three exposure schedules. Across all 225 frames, changing the scan direction never changed a wrist visibility flag. Keep the existing size correction for simulation stress. Treat the time of a small returning hop as uncertain.

[Protocol](PROTOCOL.md) · [Renderer](../../scripts/continual/row_exposure.py) · [Detections and input hashes](views.json.gz) · [Scoring](../../scripts/continual/row_exposure_score.py) · [Results](results.json) · [Tests](../../tests/test_row_exposure.py)

![All eight reconstructed activations differ from the recorded early sizes. Small differences in the trajectory on 56 move the apparent second low by several frames.](marks.svg)

## A measured discrepancy on both cameras

Reuse [CL711](../cl711_desk_cameras/README.md)'s conditional reconstruction of all eight public [Desk 65 activations](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65). The simultaneous control exactly reproduced the 225 archived observations and eight held references. The alternatives spread exposure midpoints over 32 ms from first to last raw sensor row in either direction, centered on 40 ms before each host stamp. Each row integrates for 31 ms. A box integral over piecewise constant image samples gives fractional weights at each end. Top first on the gripper sensor means left first in the rotated image. The 640 × 480 MJPG encoding, detector, arm motion, lens estimates, image noise, frame stamps, read batching and wrist pairing remain fixed. These shutters are assumptions.

Mean absolute error in reported radius divided by held radius, averaging each activation equally. All 39 early points were visible under every schedule. Large counts activations with a ratio above 1.45. Disagreement counts individual marks whose size check differed from the recorded one, using the strict interval .65 to 1.45. This isolates one check within the historical observer.

| Schedule | MAE 51–54 | MAE 55–58 | All | Large / 8 | Large marks / 39 | Disagreement 51–54 / 55–58 |
|---|---:|---:|---:|---:|---:|---:|
| Desk 65 | — | — | — | 7 | 12 | — |
| Simultaneous | .464 | .371 | .417 | 0 | 0 | 8 / 4 |
| Top first | .419 | .348 | .383 | 0 | 0 | 8 / 4 |
| Bottom first | .522 | .407 | .464 | 0 | 0 | 7 / 4 |
| Simultaneous + CL713 | .030 | .117 | .074 | 8 | 14 | 0 / 4 |
| Top first + CL713 | .077 | .089 | .083 | 8 | 11 | 1 / 2 |
| Bottom first + CL713 | .096 | .111 | .104 | 7 | 8 | 5 / 5 |

Top first lowered raw error on every activation against both controls. Its 8.1% gain over simultaneous missed the 10% screen, and the largest simulated raw ratio was .994. Bottom first rejected one mark below .65. [CL713](../cl713_sensor_residual/README.md) fits a correction from the first four simultaneous reconstructions and their associated observations. Reusing that same mapping improved size error across schedules, yet bottom first plus correction matched the number of affected activations while disagreeing on ten marks. Individual timing still matters.

On every schedule the wrist detector supplied 201/225 marks vs 164 on Desk, with 55 disagreements. From 450 ms onward it supplied 68/92 vs 45, with 41 disagreements over eight activations. On 56 it supplied 13/16 vs three. A presence flag can mask changes in pixel location and frame age. The public record does not give independently dated wrist coordinates. Investigate the wrist's visibility and background through actual departures before using it as a reliable late fallback.

## A small apparent hop can disappear

[Additional protocol](RESOLUTION.md) · [Sensitivity check](../../scripts/continual/row_exposure_resolution.py) · [Gap traces](resolution.json) · [Plot](../../scripts/continual/row_exposure_plot.py)

Use a local minimum of the measured ball-to-face gap below 3.8 held radii, confirmed by a later higher point. Include all readable centers. Against simultaneous exposure, top first lost four side detections and moved one first confirming read by −33 ms on 56. Bottom first gained one detection and moved a first confirmation by +34 ms on 57. The second confirmation on 56 moved by +100 ms. All attempts retained two minima. Median absolute changes in gap were .045 and .049 held radii on 200 and 204 paired marks. The maxima were .921 and .892.

Inspect 56 with the same reconstructed path, denser exposure sampling and two simultaneous schedules shifted by 8 ms. The gap change from 260.30 to 292.33 ms determines whether the earlier point qualifies as a low. Recorded gaps rose by .308 radii. Simulated gaps were much closer. Numbers below use 33 samples per shutter. At 11 samples the same minima and confirming reads were chosen.

| Exposure | Gap change | Second minimum stamp, ms | Confirmation read, ms |
|---|---:|---:|---:|
| Simultaneous | +.0742 | 260.30 | 299.47 |
| Top first | +.0890 | 260.30 | 299.47 |
| Bottom first | −.0038 | 356.51 | 399.85 |
| Simultaneous 8 ms later | +.0759 | 260.30 | 299.47 |
| Simultaneous 8 ms earlier | −.0525 | 388.45 | 432.73 |

The earlier simultaneous exposure skipped the same small hop, changing the confirmation by 133 ms. It also moved the second confirmation by 33 ms on 52. Neither scan direction changed either low on 51 or 52. Tripling integration density preserved both labels on all four selected examples under all five schedules. The apparent timing jump survived denser integration and could occur with ordinary phase changes. This limits inference about scan direction from a delayed optical label.

**Decision.** Reject rolling shutter alone as an explanation under this reconstruction. Before using a local minimum as a return lesson, check the ordering margin between neighboring gaps and whether an alternative timing makes the hop disappear. The path reconstruction already used the observed gaps with a common midpoint. It cannot identify the camera readout, recover the exact motion between frames, establish contact or tell what different actions would do. All cases are previously reviewed development examples. No physical setting, release rule, learning algorithm or motor change.

## Reproduction

Use the public Git object at aa3cc1bef6b0, NumPy 2.5.4 and OpenCV 4.12.0 with one numerical thread. The score command checks the saved marks and source hashes without rendering. The first and third commands recompute the corresponding films. To regenerate in a separate copy without the generated files, add `--record` to the three study commands in order. Generate the optional figure there with `python -m scripts.continual.row_exposure_plot` using Matplotlib 3.11.2.

```sh
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.continual.row_exposure
.venv/bin/python -m scripts.continual.row_exposure_score
.venv/bin/python -m scripts.continual.row_exposure_resolution
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_row_exposure.py
```

Single-core CPU seconds including interpreter startup were 70.28 for the primary render, .28 for scoring, 33.30 for the additional check, .24 for score verification, 2.25 for two test passes and 2.51 for the plot and preview. Total 108.86 excluding inspection. Ten final tests passed.
