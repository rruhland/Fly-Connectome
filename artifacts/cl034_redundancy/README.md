# CL034 · Learning which movement can be tracked

[Protocol](PROTOCOL.md) · [Practice alternatives](../../scripts/continual/redundancy.py) · [Learner and scoring](../../scripts/continual/posture_memory.py) · [Choices and outcomes](results.json)

The same contact goal often admits different combinations of shoulder, elbow and wrist movement. Choose a posture from the teacher's candidates using the expected joint error. Update a separate seven-coefficient linear fit per joint from the chosen attempt's encoder error. No unplayed outcome, perturbation result or future feedback enters selection. The alternatives themselves still use an offline teacher with access to the true incoming flight and original CL029 contact timing. This is training evidence only.

| One choice | First 11 legal / paired | Later 16 legal / paired | Later median error, radians |
|---|---:|---:|---:|
| Carry | 5 / 3 | 8 / 5 | 0.082 |
| Wins only | 4 / 3 | 4 / 2 | 0.196 |
| Faults only | 5 / 4 | 8 / 5 | 0.100 |
| Reset at switch | 5 / 3 | 7 / 4 | 0.150 |
| Frozen at switch | 5 / 3 | 6 / 4 | 0.128 |
| Geometry | 3 / 1 | 6 / 4 | 0.485 |
| Simple joint speed | 3 / 2 | 5 / 3 | 0.177 |
| Latest | 3 / 1 | 4 / 1 | 0.196 |
| Best in hindsight | 6 / 5 | 11 / 10 | — |

Carry earned only one more stable win than geometry on the later inputs and tied faults only. The learning criterion failed. Both carry and faults only met the separate opportunity criterion, adding the same five paired wins relative to stand TT2051 but losing five and four respectively. The two unscreened approaches count as failures. Paired success requires both ±1 mm shifts. All 25 common readings were observable. CL033 first-option joint readings, outcomes and approach records matched exactly within numerical tolerance. Total native cost was 596 measurements in 32.26 CPU seconds. The 83 other higher shots offer an independent launch-group test before considering public distillation.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.redundancy
.venv/bin/python -m scripts.continual.posture_memory
.venv/bin/python -m pytest -q tests/test_posture_memory.py
```
