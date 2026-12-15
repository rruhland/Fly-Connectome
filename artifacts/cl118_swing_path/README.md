# CL118 · Replaying the approach to the strike

[Protocol](PROTOCOL.md) · [Trajectory transport](../../scripts/continual/swing_path.py) · [Recount](../../scripts/continual/swing_path_score.py) · [Results](results.json)

**Storing the complete backswing added only one reliable arrival to the available movements.** On the 18 higher CL048 and CL064 inputs we paired all 61 earlier demonstrations with the same forecast, joint target, rate and strike time as [CL090](../cl090_drive_recall/README.md). The prior player synthesized a new ramp to reach the target. Here we reconstructed the 33 reference positions including the initial posture from CL034 and CL035. We mirrored the displacement from the intended strike, stretched preparation up to eight ticks before the strike, then played at the original speed. A linear offset starting at the current reference vanished by the beginning of the rise. The issued commands were rate and range limited.

| Quantity | Generated approach | Recorded approach |
|---|---:|---:|
| Paired commands making contact out of 1,098 | 350 | 337 |
| Nominal legal | 118 | 105 |
| Nominal and both endpoints | 49 | 50 |
| All nine | 36 | 34 |
| Optical nearest, legal out of 18 | 11 | 10 |
| Optical nearest, all nine | 2 | 3 |
| Any option including TT2051, legal | 13 | 14 |
| Any option including TT2051, all nine | 7 | 8 |

Every paired command sequence changed. Seven donor and arrival pairings gained all-nine success and nine lost it. Optical nearest gained 8 and 35 and lost 33 on the same criterion. Keeping both banks and the deployed motor available added only case 21 to reliable coverage and case 23 to nominal coverage. The combined bank includes hindsight choices. Stop this trajectory representation.

All 61 reconstructed source commands reproduced under identity transport. Replays of the direct player and nearest high ramp matched CL090 awards and approach records. For a reliable return a single action must survive nominal and all eight starting height changes from −1 to +1 mm at quarter-mm spacing. Failed nominal or endpoint checks stop further work. The 1,702 native evaluations cost 21.42 CPU seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Optional recapture changes hashes
# .venv/bin/python -m scripts.continual.swing_path
.venv/bin/python -m scripts.continual.swing_path_score
.venv/bin/python -m pytest -q tests/test_swing_path.py
```
