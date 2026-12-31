# CL2096 · Can the learner feel the blade through a delayed camera?

**It learned which motion reaches the paddle. The gain in prediction did not reliably produce more powered bounces.** Retain this as a measurement, reject the motor change. All releases were simulated and all cameras here use approximate optical marks.

### What changed

A nine-tap, normalized least mean squares filter learns the relation between acknowledged joint reference increments and later optically measured blade speed. Every eligible new observation contributes even during a failed attempt. A causal readout includes estimated delayed motion, available joint and optical signals. It changes the three pitch rates of the previous [CL2039](../cl2039_response_rate/README.md) motor. No backpropagation, contact flag, true pose, future observations, per-setup ID, simulation rollout or planned sequence enters the controller. The 48 correction weights were acquired by whole-attempt covariance search during [practice](TRAIN.md). 266,240 simulated attempts, including mean and parent controls. The compiled player and independent reissue agreed on 5,811 active steps over four update variants. [Checks](checks.json).

### New practice rooms

On the [screen](screen.json) of 384 unseen practice rooms × six offers including waits, carried learning reached 1,393 powered openings, 462 pairs and 170 triples at 45 mm. Parent 1,366 / 441 / 149. Freezing only the new filter gave 1,415 / 462 / 183. Reset every attempt 1,416 / 456 / 176. Reversing the sign at use 1,409 / 461 / 164. Across both flexible groups the carried motor earned 669 / 219 vs parent 685 / 216. This fails the declared gate for a large projected expansion.

### Historical camera controls

The separate [comparison](HISTORICAL.md) uses 64 offers per response. Eight interpretations of the same eight releases make up each set. Keep the earlier adaptation unless both writes are disabled. Scores require upward speed above .05 m/s and simultaneous rise and clearance of at least 45 mm beginning with the second physical contact.

| Public response learner | Coupled opening / pair / triple | Shared tilt opening / pair / triple |
|---|---:|---:|
| Earlier motor | 41 / 11 / 3 | 39 / 1 / 0 |
| Carry | 42 / 10 / 2 | 39 / 1 / 0 |
| Reset filter per offer | 41 / 9 / 2 | 39 / 1 / 0 |
| Freeze filter | 41 / 9 / 2 | 39 / 1 / 0 |
| Reverse use | 40 / 8 / 2 | 38 / 1 / 0 |
| Freeze filter and older updates | 38 / 6 / 2 | 36 / 1 / 0 |

On the same carried trajectory, for all offers after the first, mean absolute error predicting a new measured blade speed was 59.25 vs 69.06 reset vs 93.29 frozen mm/s on 951 coupled reads. With shared grip it was 54.66 vs 66.61 vs 81.47 on 919 reads. Optical self-prediction alone cannot establish actual velocity at contact. Coupled normalized measured jerk went from 474 to 495 and coast distance over the first half second in hold rose from 7.42 to 10.64 encoder counts. The correction was not smoother. All 46,080 exchanges reissued across the historical controls. 158.66 retained CPU seconds. Test whether the current arm has enough time to reverse under the same limits.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/face_lesson96.py) · [Tests](../../tests/test_face_lesson96.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.face_lesson96_train verify
taskset -c 0 .venv/bin/python -m scripts.continual.face_lesson96_train fit
taskset -c 0 .venv/bin/python -m scripts.continual.face_lesson96_screen
taskset -c 0 .venv/bin/python -m scripts.continual.face_lesson96_panel coupled shared
taskset -c 0 .venv/bin/python -m scripts.continual.face_lesson96_score
.venv/bin/python -m pytest -q tests/test_face_lesson96.py
```
