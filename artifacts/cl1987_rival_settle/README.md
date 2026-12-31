# CL1987 · Staying ready through a slower incoming ball

**Median seven, 20 games above two, eight games reaching ten, best 17, no immediate failures.** On the shared 24 starts [CL1986 high](../cl1986_rival_random/README.md) had median 4.5, 18 above two, seven reaching ten and best 16. The lower quartile rose from 2.75 to three. The [CL1980](../cl1980_rally_handover/README.md) motion sometimes keeps the arm nearer the action as visual information comes in. It then commits to a reach or returns to ordinary movement.

| Comparison | Total | Longer | Shorter | Net | Net less best | Equal first changes | Direct saves / losses |
|---|---:|---:|---:|---:|---:|---:|---:|
| Settle vs high | 181 vs 149 | 11 | 9 | 32 | 19 | 19 of 22 | 1 / 0 |
| Settle vs ordinary | 181 vs 139 | 12 | 10 | 42 | 29 | 23 of 24 | 2 / 1 |

At the first change only count a direct gain on exactly equal incoming contact and bounce records. Treat even numerical mismatches as unpaired. In the high comparison 20 changes started during preparation and two followed different calibration. The much larger total margin includes downstream changes to the opponent's replies. The player retained its own 196 updates over 205 incoming shots. This does not separate earlier games from learning within a game.

**Measured cost.** Rapid joint turns increased from 3.37 to 4.72 per second, absolute jerk from 1116 to 1377 rad/s³, jerk per speed from 960 to 968 s⁻². The player returned 46/49 wide and 15/16 low, 12/12 high rear, 9/11 high front, 26/27 after high withdrawal, 31/40 on other withdrawals and 18/26 waiting. The last two groups contain 17 of the 24 losses.

Opponent replies 181/181, including two alternative placements. Lateral range −.481 to +.459 m, pace 2.30–5.38 m/s, 141 multi-variable changes. Same assistance and viewing assumptions as CL1986. The [independent witness](settle.json) verified the complete scores, launches, measured joints, contacts, placements and 376 opponent views. No unsupported projections. The successful game run emitted an EGL cleanup warning on exit. Processing including simulated rendering had 109 ms p99 on shared CPU, outside the real-time budget.

This series passed the development comparison at the cost of more abrupt motion. The comparison uses an already evaluated deck. Fresh confirmation, learning controls, wider coverage and motion quality remain important. No 30/100 or hardware claim.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_settle.py) · [Tests](../../tests/test_rival_settle.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_settle play
taskset -c 0 .venv/bin/python -m scripts.continual.rival_settle replay
taskset -c 0 .venv/bin/python -m scripts.continual.rival_settle_score
.venv/bin/python -m pytest -q tests/test_rival_settle.py
```
