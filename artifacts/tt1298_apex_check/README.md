# Does adapting online improve height control?

**Mean absolute error fell 43% on four new wrist releases**, from 39.9 mm frozen to 22.8 mm online. All eight runs reached the seven-second cap. This establishes a repeatable tracking gain on this synthetic setting. Survival was tied.

| Release | Online error (mm) | Frozen error (mm) | Online / frozen bounces |
|---|---:|---:|---:|
| 1298121201 | 18.1 | 35.1 | 21 / 19 |
| 1298121202 | 25.7 | 39.7 | 21 / 19 |
| 1298121203 | 28.0 | 37.9 | 22 / 19 |
| 1298121204 | 19.4 | 46.9 | 21 / 18 |

Both players began every release with the same TT1290 table checkpoint and no previous bounce trials. Both received live wrist images and joint feedback. Only one updated its estimates. The metric compares the first 15 earned rises to 120 mm, then weights each release equally. There are four paired releases on one previously tested dynamics combination. Flights in a release are dependent.

[TT1297](../tt1297_height_pairs/README.md) failed an exact match on the first flight record. For this repeat the [plan](protocol.json) requires identical release, contact, commands through launch and all first flight fields except gap. That field measures the largest separation from the moving paddle through apex, which can change after takeoff. The physical verifier still checks separation on every flight. In all four new pairs the first command difference occurred after launch, and only gap differed on the first flight.

[Summary](summary.json) · [TT1297 diagnosis](diagnosis.json) · [Runner](../../scripts/experimental/tt1298_apex_check.py) · [Tests](../../tests/test_tt1295_coupled_shift.py)

Recompute both reports from the repository root with the enrolled files and a clean environment.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m scripts.experimental.tt1298_apex_check report
.venv/bin/python -m pytest -q tests/test_tt1295_coupled_shift.py
```
