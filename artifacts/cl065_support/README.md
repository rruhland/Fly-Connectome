# CL065 · Base height trades deep coverage for high returns

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/support_capture.py) · [Native comparison](../../scripts/continual/support.py) · [Results](results.json) · [Movement test](../cl066_arc_lift/README.md)

Keep the lower stand. We replayed the first arm movement on all 41 arrivals earned during continuous stand play in CL048 and CL064. Entries show legal returns with the subset surviving both ±1 mm vertical ball shifts in parentheses.

| Arrivals | Low stand | Raised 60 mm | Clamp |
|---|---:|---:|---:|
| CL048, 21 | 9 (8) | 6 (6) | 3 (1) |
| CL064, 20 | 9 (7) | 9 (6) | 4 (1) |
| Deep, 14 | 13 (12) | 6 (6) | 0 (0) |
| Shallow, 27 | 5 (3) | 9 (6) | 7 (2) |
| Higher forecast, 18 | 3 (0) | 10 (7) | 5 (2) |
| Lower forecast, 23 | 15 (15) | 5 (5) | 2 (0) |
| Overall, 41 | 18 (15) | 15 (12) | 7 (2) |

Raising the base added eight stable returns and displaced eleven, including eight deep. All twelve low deep arrivals worked on the original stand. Sixteen of the 27 shallow balls had a higher forecast versus two of the 14 deep balls. Median incoming speed along the table was 3.33 m/s on shallow vs 4.19 on deep. Median time from bounce to nearest approach or contact on the low stand was 277 vs 143 ms. Nine of 16 high shallow and ten of 11 low shallow arrivals were wide. Depth alone cannot explain these observations.

Only the low stand earned these histories. The paddle and body moved together with identical incoming state, velocities and joint commands. All 41 initial clearances passed and the low stand reproduced all hits and awards. Only the stand pair isolates height. Both sit 130 mm behind the original clamp, which has a different support. One clamp approach was unrecorded (index 29, no award). Keep it in denominators, count recorded hits only and omit missing times from quantiles. See [scoring](../../scripts/continual/support_score.py) for paired indices, contact counts and departures. These interventions provide no new streaks or opponent validation.

## Reproduction

Run at the repo root with the simulation environment. Optional capture took 45.81 CPU seconds and the 203 native trials took 18.11.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.support_capture
# .venv/bin/python -m scripts.continual.support
.venv/bin/python -m scripts.continual.support_score
.venv/bin/python -m pytest -q tests/test_support.py
```
