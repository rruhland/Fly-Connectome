# CL1923 · Knowing the ball after the fact

On [CL1916](../cl1916_recognize_motion/README.md), even giving the learner the **true previous ball** was only worth 79 powered lifts after hidden changes. Giving it the current ball gave 82. Picking the better movement with hindsight gave 85. There is little room to improve by identifying the previous response more accurately here.

[Chronological comparison](../../scripts/continual/contrast_filter_score.py) on four groups of six releases with both laws. Initial action rehearsal. Reuse the responsive records only when selecting their exact action. All estimates come from previously chosen observations. Use the first two apparent side-camera rebounds on the completed drop, the two approach speeds, and the blade speed and acceleration around the second low. Calibrate a linear discriminant with a covariance penalty on the 24 labeled pairs from [CL1902](../cl1902_repeat_damping/README.md). The binary group label is simulation supervision in practice. No physical ground truth, fitted velocities from the simulator or group labels enter the optical features. Missing first observations substitute the prior. Missing second observations give no update. Mix the posterior toward the other material with probability .20 between drops. Pick mixed if the resulting probability exceeds .5. Latest instead keeps only the most recent likelihood. Reverse negates the new evidence.

| Steady / hidden changes on drops 3 and 5 | Powers | Timing floor | Pairs reached | Triples | Rapid measured turns |
|---|---:|---:|---:|---:|---:|
| Rehearsal | 75 / 75 | 72 / 72 | 27 / 27 | 0 / 0 | 28 / 28 |
| Mixed | 78 / 78 | 74 / 74 | 24 / 24 | 6 / 6 | 83 / 83 |
| CL1913 carried contrast | 82 / 76 | 77 / 74 | 28 / 25 | 6 / 3 | 60 / 54 |
| Second coefficient alone | 82 / 77 | 79 / 75 | 28 / 26 | 6 / 3 | 57 / 48 |
| Optical context | **84 / 79** | 81 / 77 | 30 / 28 | 6 / 3 | 54 / 52 |
| Latest context only | 83 / **81** | 80 / 78 | 30 / 29 | 5 / 4 | 46 / 46 |
| Reversed | 70 / 74 | 67 / 70 | 22 / 23 | 0 / 3 | 46 / 51 |

Each column compares schedules built from the same paired responsive outcomes. 48 openings preserved. A power is an active rise of 45 mm with upward blade speed over 50 mm/s counted consecutively from the second contact before expiry. Timing floor sums the minimum of 13 offsets within ±10 ms on each drop. At 50 mm the context policy scored 78 / 75 with floors 72 / 69.

The richer predictor identified 40/48 laws after rehearsal and 41/48 after mixed, compared with 42 and 40 using the coefficient alone. On CL1909, 70 of 72 predictions defaulted or pointed to constant compared with 67 using the coefficient, including three missing observations. After switches, cumulative context identified 38/48 after observing the result and 23/48 by the time it had to choose. Only two out of 16 choices agreed with the material on the actual change or restoration. Accuracy is an imperfect control objective. The steady score even beat selection by true current law. No evidence for reliable adaptation after sudden change or transfer to the real device. Calibration and controls used inspected development panels.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/contrast_filter.py) · [Tests](../../tests/test_contrast_filter.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.contrast_filter_score
.venv/bin/python -m pytest -q tests/test_contrast_filter.py
```
