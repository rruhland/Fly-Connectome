# CL116 · Prior aim experience saved a sensitivity check and no nominal returns

[Plan](PROTOCOL.md) · [Native replay](../../scripts/continual/aim_memory.py) · [Memory and scorer](../../scripts/continual/aim_memory_score.py) · [Choices and probes](results.json)

**Stop this action family.** Even choosing with hindsight gave eight legal responses to 18 higher inputs, the same as leaving the aim alone. Both continuing and frozen learned when to raise the blade on case 11, which was already a nominal win. That made it legal under all nine height shifts. There was no other reliability gain available.

Practice comprised the ordinary and +40 mm responses to each of the 18 [CL115](../cl115_vertical_drive/README.md) arrivals. Each observation was the fraction of nine shifts returned legally. Estimate a local probability of a legal return separately for each action, using clock, height and absolute lateral forecast. Transfer to the 18 higher CL087 and CL088 arrivals in historical order with launches disjoint from practice and the original demonstrated strokes. After each selection update only from that movement's nominal legal outcome. Restricted learners use the full shared prior. The clock rule came from observing shorter deadlines on earlier reliable gains.

| Selection | Lifts | Legal | All nine | CL087 / CL088 all nine |
|---|---:|---:|---:|---:|
| Ordinary or reset each time | 0 | 8 | 5 | 4 / 1 |
| Always raised | 18 | 7 | 5 | 4 / 1 |
| Clock at most 22 ticks | 7 | 7 | 5 | 4 / 1 |
| Carry or update on faults | 3 | 8 | 6 | 5 / 1 |
| Frozen | 2 | 8 | 6 | 5 / 1 |
| Update on wins | 1 | 8 | 6 | 5 / 1 |
| Cold then update | 2 | 8 | 5 | 4 / 1 |

Carrying memory changed one more choice than freezing, with no change in wins. Including the 24 unchanged lower shots gives 18/42 legal for both and 13/42 all-nine. Frozen probes on the same 18 practice inputs before and after transfer went from 12 to 11 legal and two to four reliable. Both original reliable wins survived. Those probes reuse practice labels. No independent retention claim.

The grip correction at each onset is the one already earned by the historical player. It stays fixed when we intervene. Later exposures are therefore conditional on those original actions. No streak credit. The nominal and all-nine flags for the original high movement matched CL096. The 126 native trials used 70.98 worker CPU seconds. The evaluator stops testing remaining heights once a nominal or endpoint loss rules out all-nine success. No award frequency can be inferred from these incomplete grids.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1
# Native generation skips completed shards
# .venv/bin/python -m scripts.continual.aim_memory
.venv/bin/python -m scripts.continual.aim_memory_score
.venv/bin/python -m pytest -q tests/test_aim_memory.py
```
