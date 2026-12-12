# Three earlier preparation commands recovered two late blocks

The [TT1396](../tt1396_marked_block/README.md) games contained four low blocks with only 12–14 control intervals from partner departure to swing onset. All four failed. In a matched training replay, starting pan and wrist bend earlier recovered **two of four**, including one of the two failed follow-ups. The other follow-up left the paddle moving forward at 3.91 m/s and still lost.

| Slot / leg | Original | Pan alone | Wrist alone | Both | Reverse | Forward exit with both |
|---|---:|---:|---:|---:|---:|---:|
| 13 / 2 | 87 | 83 | 83 | 88 | 87 | −4.21 |
| 15 / 2 | 93 | 88 | 84 | **72** | Miss | +3.71 |
| 18 / 1 | 90 | 91 | **69** | **69** | Miss | +3.04 |
| 19 / 2 | 90 | 81 | 83 | 70 | Miss | +3.91 |

Values are the projected ball-center offset in mm at the training referee's approach sample. Bold indicates a legal return. The last column uses m/s. On three of four, both adjustments reduced offset versus baseline and retained a contact where the reverse adjustment missed. On slot 13 the original ball passed to the right of the paddle center. Moving farther left had little benefit. On the three improved cases the ball had passed to its left and below it. [All nine trajectories](../tt1411_block_trajectories/README.md)

**Timing is privileged.** For each case, reproduce the physical launch up to 12 commands before the archived onset, after the opponent's departure. For three controls replace just pan and wrist bend with +0.8 and −0.8 respectively, test each alone, and test the opposite pair. Retain the remaining nine signed preparation commands. Recompute the TT1396 block using the changed reference and archived camera stream. The paired change put onset pan at 0.40 rad and wrist bend at 1.06–1.07 rad. The TT1105 training referee reproduced all four unchanged signed block tapes, onset joint angles, separation velocities and awards. The same inputs supplied the comparison. The pilot passed its diagnostic gate.

The four cases were selected after inspecting losses. No new game, live camera, independent reissue of modified tapes or retention check was attempted. The intervention depends on the future onset and is unsuitable for deployment. Runtime after imports was 14.9 process CPU seconds on one core.

[Plan](protocol.json) · [Signed tapes and outcomes](summary.json) · [Source](../../scripts/experimental/tt1410_short_preparation.py) · [Tests](../../tests/test_tt1410_short_preparation.py)

Use the existing environment from the repository root.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1410_short_preparation
taskset -c 1 .venv/bin/python -m scripts.experimental.tt1411_block_trajectories
taskset -c 1 .venv/bin/python -m pytest -q tests/test_tt1410_short_preparation.py
```
