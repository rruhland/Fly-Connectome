# CL123 · Does recalled movement predict paddle lift before the first contact?

[Protocol](PROTOCOL.md) · [Recount](../../scripts/continual/vertical_recall.py) · [Results](results.json)

Reconstructed every CL122 joint prediction score from the issued actions. Estimate the vertical displacement of the blade over a single control interval using the same TT1065 optical map for predicted and observed encoders, then scale to mm/s. For each later release, average absolute error over full intervals from tick six until the first contact. Average the three later releases equally. The last full interval and the interval containing the impact use one sample per release. Native event times are used only for evaluation.

| Predictor | CL017 pre-impact | Last | Impact | CL086 pre-impact | Last | Impact |
|---|---:|---:|---:|---:|---:|---:|
| Posture recall | 10.49 | 4.28 | 29.42 | 18.02 | 17.04 | 37.22 |
| Reset drop bank | 22.81 | 38.94 | 57.00 | 27.70 | 26.38 | 85.10 |
| Pooled | 23.60 | 23.88 | 40.20 | 26.66 | 32.15 | 48.13 |
| Magnitude | 22.41 | 21.76 | 38.58 | 25.74 | 26.71 | 44.76 |
| Half response | 24.03 | 39.87 | 67.15 | 28.63 | 43.48 | 72.17 |
| Reference change | 10.54 | 15.41 | 25.02 | 43.25 | 85.22 | 95.28 |
| Zero | 21.79 | 56.98 | 78.58 | 47.85 | 97.19 | 111.28 |

CL086 cleared the gate. CL017 missed it. The pre-impact reference comparison on CL017 depended on the release. Recall scored 18.35 vs 8.55 on the second drop, 5.45 vs 8.58 on the third and 7.67 vs 14.48 on the fourth. Omitting either of the latter two loses the advantage. On first exposure recall and reset were identical, with 18.20 and 41.45 mm/s pre-impact errors across the two panels.

**Keep the existing bounce controller.** This small screen measures prediction on controlled recordings. A common map can hide tool errors, and one control interval averages over several native steps. A more accurate estimate alone cannot establish improved impact velocity or first rise. The separate strict first-five pooled comparisons in CL122 also fell short. No new physics runs or actual robot tests. Scoring took 1.98 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.vertical_recall
.venv/bin/python -m pytest -q tests/test_vertical_recall.py
```
