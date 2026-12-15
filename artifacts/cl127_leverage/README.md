# CL127 · A longer handle exchanges lower coverage for higher coverage

[Plan](PROTOCOL.md) · [Native rehearsal](../../scripts/continual/leverage.py) · [Scoring](../../scripts/continual/leverage_score.py) · [Results](results.json)

**Stop this tool change.** Adding 40 mm put six more high shots within reach of a reliable movement but lost five lower shots, including four that were reliable under ordinary control. Only 30 in the six difficult cases gained a reliable movement. Even using privileged target selection, 0, 18, 26 and 28 remained without a reliable high return on either tool.

Each cell is nominal legal / legal across all nine initial heights, at least one qualifying action per input. An ordinary replay uses the fixed baseline commands from CL126. The teacher generates its own set for each body. The union tests availability.

| Group | Ordinary 92 mm | Ordinary 132 mm | Teacher 92 mm | Teacher 132 mm | Union 92 mm | Union 132 mm |
|---|---:|---:|---:|---:|---:|---:|
| Higher 18 | 11 / 2 | 10 / 8 | 11 / 8 | 14 / 12 | 13 / 8 | 15 / 14 |
| Lower 23 | 15 / 15 | 9 / 9 | 19 / 18 | 17 / 10 | 19 / 19 | 18 / 14 |
| All 41 | 26 / 17 | 19 / 17 | 30 / 26 | 31 / 22 | 32 / 27 | 33 / 28 |

Use the same 524,288 sampled joint poses per body, with a tool-specific forward map and drive leverage. Start preparation at the CL126 cue. The teacher sees the future ball trajectory. Actual tool motion and awards use native physics. Travel and clearance filtering left 973 and 991 candidate movements respectively before testing. The extended tool had 602 high candidates vs 470 on the original. Some of the difference in available wins may reflect the samples. There is no disqualification of an arrival based on the geometry screen. Each body passed initial clearance on every input. Maximum static model error across selected targets was below 7 mm in center and .003 degrees in normal.

The rigid 100 g disk is moved distally along the handle. The 15 g handle extends to keep the same overlap. Center of mass moves from 81.37 to 118.76 mm from the grasp reference. Weld and absolute mass stay fixed. This is a hypothetical swap 14 ticks before the normal trigger on earlier histories. It cannot show how the changed body would have moved in the previous rally or what length the real gripper will support.

5,146 native trajectories, 209.99 worker CPU seconds excluding startup and scoring. An initial run repeated the worker initialization at the tool switch and stopped. All 41 original-tool histories in that incomplete run were discarded and recomputed with one worker initialization per process. Its CPU time is additional and unmeasured.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Completed shards are skipped
.venv/bin/python -m scripts.continual.leverage
.venv/bin/python -m scripts.continual.leverage_score
.venv/bin/python -m pytest -q tests/test_leverage.py
```
