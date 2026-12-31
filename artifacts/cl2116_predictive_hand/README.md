# CL2116 · Using the learned movement forecast to drive the arm

**The arm learned its own response, but better forecasting did not reliably earn more full-height bounces.** The [CL2112](../cl2112_motor_phase/README.md) predictor now directly affects all three pitch rates. It learns from every valid pair of active public reads. Control remains bounded and responds to the moving ball and body before each issue. No task label, contact flag, timing script or planner. This uses substantial bouncing practice. It does not establish zero-shot transfer or readiness for hardware.

## What changed

Starting from CL2107 with its older curve and camera memories fixed, 48 new coefficients receive optical flight estimates, current joint motion and the predicted next two-read velocity from three decaying rotary traces. An RLS update matches the forecast to actual movement after two encoder intervals, independent of contact or reward. Rate control is acquired by rank-based evolution over 400 populations of 24 plus two diagnostics on eight installations with four offers each. The old rate envelope, reversal-based entry and independent interruption rules stay in place. The [accelerated checks](checks.json) found zero disagreements on 5,295 active proposals using random or zero coefficients under all five memory modes. Direct stepping checked the motions and three height grades.

[New synthetic practice distribution](screen.json), 2,304 offers. Each column counts runs reaching the stated number of consecutive powered lifts of at least 45 mm. The first physical impact is excluded.

| Predictor | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|
| Carry from table | 1,203 | 330 | 92 | 23 |
| Clear after each offer | 1,203 | 328 | 91 | 23 |
| Frozen at table | 1,201 | 325 | 89 | 22 |
| Reflect change around prior | 1,176 | 315 | 89 | 24 |
| Carry from zero | 1,205 | 329 | 92 | 22 |
| Earlier control | 1,115 | 316 | 94 | 24 |

No eights. Against earlier control, 99 new openings and 11 lost, 53 pairs gained and 39 lost. Learned motion helped first contact and pairs. New memory effects were much smaller. Compared with clearing memory, five pairs gained and three lost, only one net advantage after omitting the best room. Against frozen seven gained and two lost. The table prior contributed no clear advantage over learning from zero. On flexible tools 162 pairs vs 163 earlier. With coupled response 174 vs 177.

## Reconstructed desk, development releases at +160 mm

All active trials used [CL2111](../cl2111_reversal/README.md) two-camera evidence. The no-correction comparator reproduced the older fixed policy exactly. All 30,720 decisions, receipts, memory digests, bounds and scores were rechecked. No controller earned three at 45 mm. Two of the first eight attempts in projection earned powered pairs, two of four in rendering under all tested conditions.

| Cases | Predictor | Opened | Two | Two at 50 mm | Three at 25 mm | Later forecast MAE |
|---|---|---:|---:|---:|---:|---:|
| 64 projected | Carry | 48 | 15 | 10 | 4 | .526 |
| | Clear | 48 | 16 | 10 | 4 | 1.030 |
| | Frozen | 48 | 14 | 10 | 4 | 1.549 |
| | Cold | 48 | 15 | 10 | 4 | .473 |
| | Earlier | 48 | 13 | 11 | 3 | — |
| 32 paired MJPG | Carry | 27 | 11 | 7 | 5 | .530 |
| | Clear | 27 | 11 | 7 | 5 | .957 |
| | Frozen | 27 | 10 | 7 | 5 | 1.474 |
| | Earlier | 27 | 14 | 9 | 4 | — |

Mean absolute error in encoder counts per nominal 33 ms interval on subsequent offers, evaluated on each controller’s own motion. The MJPG carried movement changed 22 of 32 command histories vs frozen. Normalized measured jerk fell 618→573 s⁻² compared with earlier control, measured rapid turns 6.66→5.22/s and travel after stopping 8.91→6.78 encoder counts. Similar measured speed near .20 rad/s. Three earlier pairs lost and none gained at full height. Keep the response forecast for further learning, reject this player as an upgrade. Carrying memory alone cannot fix insufficient upward speed on later contacts. No changes to equipment, supervisor or live launcher.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/predictive_hand116.py) · [Tests](../../tests/test_predictive_hand116.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.predictive_hand116_train verify
taskset -c 0 .venv/bin/python -m scripts.continual.predictive_hand116_train fit
taskset -c 0 .venv/bin/python -m scripts.continual.predictive_hand116_screen
taskset -c 0 .venv/bin/python -m scripts.continual.predictive_hand116_panel desk
taskset -c 0 .venv/bin/python -m scripts.continual.predictive_hand116_panel render
taskset -c 0 .venv/bin/python -m scripts.continual.predictive_hand116_score
.venv/bin/python -m pytest -q tests/test_predictive_hand116.py
```
