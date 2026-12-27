# CL1682 · How much of the body estimate travels?

**The actuator family mattered.** On fixed CL1678 camera films, prior experience from the same setup retained 31 hits, experience from another setup with the same response family 29, and the two opposite-family substitutions 24 and 26. A snapshot of the estimate at activation matched the full score. Reliable improvement over a reset is still missing.

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/history_transplant.py) · [Results](results.json.gz) · [Tests](../../tests/test_history_transplant.py)

For each of the [CL1678](../cl1678_opening_tree/README.md) split tree releases, hold the incoming mechanical state, public camera evidence, opening and revision choices, and deadline fixed. Preserve every prior offer in its own original stream. Replace the incoming eight-tap response per joint **and** the covariance before issuing new joint rates on that drop. Only previously completed offers can contribute. Receivers continue updating unless specified. Reproduce every original command exactly and every contact within 1e−7. This intervention isolates the use of identity and history in execution. It cannot measure the resulting camera feedback.

| Incoming state | Hits | Drops with ≥1 | Gain / loss vs own | At 40 / 50 mm | Sum of timing minima |
|---|---:|---:|---:|---:|---:|
| Own | 31 | 19 | 0 / 0 | 33 / 26 | 28 |
| Same family, group XOR 2 | 29 | 18 | 1 / 3 | 31 / 26 | 27 |
| Opposite, XOR 1 | 24 | 14 | 0 / 7 | 27 / 21 | 22 |
| Opposite, XOR 3 | 26 | 16 | 1 / 6 | 28 / 22 | 23 |
| Exchange shoulder and elbow | 27 | 17 | 1 / 5 | 28 / 21 | 22 |
| Reset on each offer | 29 | 17 | 1 / 3 | 30 / 26 | 26 |
| Snapshot at activation | 31 | 19 | 0 / 0 | 32 / 26 | 28 |
| Fixed prior | 28 | 16 | 1 / 4 | 28 / 27 | 27 |

Count consecutive qualifying impacts from the second before expiry. Speed must exceed 50 mm/s and the rise must reach 45 mm unless indicated. Sum each release's minimum over −10, 0, +10 ms free flight. The exchange switches joint assignments even for the initial prior. First offers had identical writes across the unmodified donor, own and reset histories. The four installation groups differ in more than the response family, so the two opposite comparisons have correlated errors.

## How close were the gains?

| Drop | Own rise, mm | Reset rise, mm | Own upward speed, mm/s |
|---|---:|---:|---:|
| 167811 | 45.44 | 39.83 | 99.51 |
| 167814 | 46.41 | 42.38 | 73.25 |
| 167824 | 45.21 | 38.38 | 112.87 |
| 167803 | 43.45 | 46.47 | 57.35 |

These are the four altered first lifts against reset, all weak responses. None of the three gains was preserved over all three timing offsets. The prior helped on 167803. The snapshot changed 13 tapes while preserving all nominal scores. Retaining the previous fit had more detectable impact here than reading updates within the drop.

After the eight main entries, each array gives 64 bit masks using the [CL1670](../cl1670_recourse_factor/README.md) direct term intervention. Bits 0–2 replace the learned shoulder, elbow and wrist contributions with the prior before revision. Bits 3–5 do the same after revision. Learning still occurs. Removing just the earlier elbow or wrist contribution cost two or three hits, respectively. Removing only the early shoulder changed four scores with zero net change. The masks are mechanical probes on a known panel. Do not select a new actor from this sweep. Recorded cost 19.10 CPU seconds.

### Reproduce

Use a separate checkout with this study's outputs absent and Markdown retained. Keep the input studies intact. From the repository root with the existing Python, OpenCV, C++, EGL and Node environment, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.history_transplant
.venv/bin/python -m pytest -q tests/test_history_transplant.py
```
