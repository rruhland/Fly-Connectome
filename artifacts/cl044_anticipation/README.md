# CL044 · Starting the shoulder and elbow earlier changed reach but cost returns

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/anticipation.py) · [Scores](results.json) · [Audit](../../scripts/continual/anticipation_score.py) · [Tests](../../tests/test_anticipation.py)

The arm sees an early public optical cue 3 to 8 controls before the usual trigger. The immediate policy uses the TT2051 windup calculated from that observation. The learner predicts a correction to the windup from differences observed between previous early and normal triggers. Both start moving the shoulder and elbow as soon as the cue appears. At the normal trigger the policy recomputes the learned movement from the reached joint angles and references. The archived optical trajectory remains fixed. The learner never receives a time-to-trigger label, the alternate action's feedback or sensitivity measurements.

All policies practiced on 25 TT2260 approaches before 36 other approaches from TT2280 and TT2290. These two blocks have 11 and 22 launch IDs with none in common. The table reports nominal legal returns followed by returns also legal with both ±1 mm initial height changes. Low and high split the later 36. The last column reuses the same first 25 probes with memory frozen on either side of the second block.

| Method | Practice 25 | Later 36 | Higher 16 | Low 20 | Paired prior probes |
|---|---:|---:|---:|---:|---:|
| Original TT2051 | 17 / 16 | 21 / 19 | 4 / 4 | 17 / 15 | 16 → 16 |
| Immediate | 19 / 13 | 17 / 17 | 4 / 4 | 13 / 13 | 13 → 13 |
| Carry | 19 / 13 | 17 / 17 | 4 / 4 | 13 / 13 | 12 → 12 |
| Frozen | 19 / 13 | 17 / 17 | 4 / 4 | 13 / 13 | 12 → 12 |
| Reset | 19 / 13 | 17 / 17 | 4 / 4 | 13 / 13 | 13 → 13 |
| Wins only | 19 / 13 | 17 / 17 | 4 / 4 | 13 / 13 | 13 → 13 |
| Faults only | 19 / 13 | 17 / 17 | 4 / 4 | 13 / 13 | 13 → 13 |

**Stop this preparation.** Relative to ordinary on the later block all six prepared methods gained paired wins 52 and 56 and lost 30, 36, 39 and 44. Only 52 was a new high win, below the three required even with hindsight. Carry changed 29 of 36 preparatory command sequences compared with immediate at a tolerance of 0.000001. No nominal or paired award changed between these prepared methods. The mean norm of windup prediction error was 0.034 rad with carry, 0.025 with immediate, 0.039 frozen and 0.029 reset.

On the high approaches carry changed shoulder angle at commitment by a median +0.117 rad and inferred pre-contact blade height by +19.2 mm. On low ones the changes were +0.010 rad and +3.2 mm. The blade comparison uses the CL040 common measurement time. One low case, 59, lacked an eligible measurement. Clearances at the start and ordinary nominal outcomes matched requirements on every case. The ±1 mm test starts eight controls earlier than CL028, so paired counts should only be compared within this experiment.

This is a native motor replay on the CL026 stand with no live opponent, new camera acquisition or streak credit. The first eight controls of every final rollout reproduced the provisional rollout's joint and reference history. The original branch reproduced the saved normal-trigger joint readings. The comparison took 36.44 CPU seconds for 2,582 native runs including provisional rollouts and repeat probes.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional native trials
# .venv/bin/python -m scripts.continual.anticipation
.venv/bin/python -m scripts.continual.anticipation_score
.venv/bin/python -m pytest -q tests/test_anticipation.py
```
