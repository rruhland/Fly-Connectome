# CL117 · Does a table stroke predict wrist-only bouncing?

[Protocol](PROTOCOL.md) · [Scorer](../../scripts/continual/drop_motion.py) · [Per-window errors](results.json) · [Table model](../cl112_motion_memory/README.md) · [Drops](../cl017_compact_switch/README.md)

**Stop transfer of this table model to the compact drop.** Starting with table memory hurt the first 100 ms forecast on all four changed-physics releases and their matched native controls. Updates improved little over frozen memory on the first five forecasts. Neither gate passed.

Each archived ramp drop starts independently from the same 1,470 table transitions. Use the just-issued target for the next six ticks, with no knowledge of subsequent commands. Mean absolute joint error in milliradians averages five axes, then windows within each release, then four releases. Fixed speed and exact reference tracking tie to the shown precision. Cold begins at fixed speed.

| Physics | Windows | Carry | Frozen | Cold | Nearest | Fixed | Stationary |
|---|---|---:|---:|---:|---:|---:|---:|
| Changed | First | 3.81 | 3.81 | 2.63 | 3.84 | 2.63 | 4.19 |
| Changed | First five | 7.35 | 7.39 | 7.02 | 7.17 | 6.98 | 8.46 |
| Changed | Later 15 | 6.37 | 6.75 | 6.35 | 6.35 | 6.37 | 7.13 |
| Native | First | 2.79 | 2.79 | 1.61 | 2.91 | 1.61 | 4.07 |
| Native | First five | 6.64 | 6.72 | 6.22 | 6.44 | 6.23 | 7.19 |
| Native | Later 15 | 5.78 | 6.00 | 5.75 | 5.80 | 5.76 | 6.89 |

The initial forecast runs from tick six through tick twelve before any drop write. The first impact occurred by the endpoint on two changed and three native releases. All 160 endpoints were present. On changed releases the first five forecasts gave 8.84 mm carried versus 8.31 mm fixed center error through the TT1065 optical map. This is an encoder comparison using a common map.

**Offline diagnostic.** Supplying all six recorded commands lowered changed-physics first-five errors to 1.98 carried, 2.80 frozen and 1.45 cold. Even knowing the subsequent actions, table experience hurt compared with learning from scratch. Future commands depend on later feedback and are unavailable at prediction time.

After 120 completed transitions per drop, 60 of 61 held rapid table probes with endpoints still averaged 11.92 mrad and 15.39 mm. A follow-up check found that zero of the 300 joint fits per revisit selected a drop transition among their 48 neighbors. This checks separation of movements. No evidence here establishes retained play, better bouncing or a physical result. All models saw the same archived wrist controller actions.

Scoring took 3.31 CPU seconds after imports. From the repository root run

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
.venv/bin/python -m scripts.continual.drop_motion
.venv/bin/python -m pytest -q tests/test_drop_motion.py
```
