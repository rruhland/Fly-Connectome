# CL1999 · A return can count even while the paddle clips the table

A full shadow of the native court found **four games with a table overlap**. All were in the earlier [settle comparison](../cl1987_rival_settle/README.md). Twelve separate runs of negative distance occurred, all between the learner paddle and table. The deepest was **12.78 mm** in game 23. The previous shorter window had captured 7.7 mm. No other monitored pair intersected. Game indices begin at zero.

| Matched 24 | Native median | Native total | Affected games | Median before first overlap | Total before first overlap |
|---|---:|---:|---:|---:|---:|
| Earlier high | 4.5 | 149 | 0 | 4.5 | 149 |
| Earlier settle | 7 | 181 | 4 | 4 | 161 |
| Next high | 3.5 | 116 | 0 | 3.5 | 116 |
| Next settle | 5 | 139 | 0 | 5 | 139 |

The second score is a physical feasibility diagnostic. Give credit only for returns already earned strictly before the first overlap in the game. Respect previous serves. The first crossings were after 4, 1, 12 and 3 returns in games 9, 10, 19 and 23. The median improvement seen on the earlier roster disappears with this diagnostic. The [fresh improvement](../cl1993_rival_confirm/README.md) survives.

Each of the 559,971 sampled states includes the true native joint coordinates copied into the TT462 CAD shadow. Inspect the state before each 480 Hz physics step and again after the last one. Distances are in metres. The minimum per game in the summary is in millimetres, right censored at 25 mm. The physics and scoring see no changes. This checks the existing monitored geometry at the sampled instants. It cannot certify interpolation between steps or the physical setup. Repeat the check on proposed changes, including preparation and withdrawal. The main passes used 844.5 CPU s. A pilot and an interrupted baseline pass added about 196 s.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_clearance.py) · [Tests](../../tests/test_rival_clearance.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clearance earlier
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clearance settle
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clearance high
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clearance baseline
taskset -c 0 .venv/bin/python -m scripts.continual.rival_clearance_score
.venv/bin/python -m pytest -q tests/test_rival_clearance.py
```
