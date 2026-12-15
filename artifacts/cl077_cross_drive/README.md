# CL077 · Whole movements rarely transferred to new high shots

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/cross_drive.py) · [Audit](../../scripts/continual/cross_drive_score.py) · [Results](results.json) · [Trials](cross.npz)

**Stop borrowing the complete movement.** Of eight additional stable shallow returns found by the [teacher](../cl076_earned_access/README.md), the raw library covered only three using another archive's strokes, even with perfect choice in hindsight. A single blade position adjustment using the forecast covered one. Both failed the four-shot gate. Two additional shallow wins from borrowed movements were outside the teacher's sampled solutions, confirming that the original screen was incomplete.

| Choice | Legal / stable of 41 | Stable of 27 shallow | Stable gains / losses overall vs TT2051 |
|---|---:|---:|---:|
| TT2051 | 18 / 15 | 3 | – |
| Any raw donor in hindsight | 19 / 17 | 7 | 5 / 3 |
| Nearest raw | 12 / 12 | 5 | 4 / 7 |
| Nearest raw only above 1.04 m | 16 / 16 | 4 | 1 / 0 |
| Any adjusted donor in hindsight | 22 / 17 | 5 | 4 / 2 |
| Nearest adjusted | 9 / 8 | 1 | 1 / 8 |
| Nearest adjusted only above 1.04 m | 17 / 16 | 4 | 1 / 0 |

On the higher forecasts, both nearest rules added the same stable win. The raw rule also displaced three original nominal wins. No rule reached the promotion threshold. As in CL076, stable requires nominal and both 1 mm trials. The hindsight rows count possible successes per input, including cases where every candidate choice would be wrong for another input.

**Design.** Select the central stable early stroke per successful source by scaled joint, rate and time distance. Mirror to the current side and carry the source timing residual relative to the new TT1730 forecast. Adjusted adds a damped correction to the forecast position in the learned TT1065 arm map. The 21 CL048 and 20 CL064 arrivals used only donors from the opposite archive with no common launch IDs. Each of 24 own-source checks reproduced its stable return in both methods and was excluded. The 492 cross-archive pairs yielded 35 raw and 26 adjusted stable pairings. Cost including positive controls and vertical stress was 1,298 trials and 22.85 CPU seconds.

[CL078](../cl078_drive_parts/README.md) asks which part of a drive can be borrowed safely in these same archives.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.cross_drive
.venv/bin/python -m scripts.continual.cross_drive_score
.venv/bin/python -m pytest -q tests/test_cross_drive.py
```
