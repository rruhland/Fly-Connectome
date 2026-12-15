# CL059 · A different racket attachment makes the right wrist action matter

[Protocol](PROTOCOL.md) · [Trials](../../scripts/continual/blade_rotation.py) · [Scoring](../../scripts/continual/rotation_score.py) · [Full results](results.json) · [Tests](../../tests/test_blade_rotation.py)

The same SO-101 clamp and TT2051 direct movement were tested with a blade rotated around its handle axis by 0, +0.12 or −0.12 rad before compiling each model. At swing onset the player either keeps its original roll target or subtracts one of the two signed offsets from that target. The model checks use the actual blade normal, local wrist axis, paddle mass and agreement of compiled arena and rollout. All 203 unchanged original results and their assigned perturbation checks match CL028. These are native practice reissues, preserving the original initial states with the new blade orientation. No game is replayed continuously with the new equipment.

| 142 historical TT2052 arrivals | Original action | Subtract .12 | Add .12 |
|---|---:|---:|---:|
| Standard blade | 84 / 69 | 65 / 45 | 60 / 45 |
| +.12 rad blade | 60 / 45 | 86 / 67 | 8 / 7 |
| −.12 rad blade | 64 / 44 | 15 / 12 | 83 / 68 |

Legal / stable returns. Stability requires original and both ±1 mm vertical changes. With known attachment, counter-rotation gains 59 and displaces 13 stable wins vs leaving the movement alone. It scores 253 legal and 204 stable out of 426 compared with 208 and 158 for the best constant. On 61 rapid inputs the gain is smaller, 31 vs 26 stable over 183 cases with seven gained and two displaced. Correct action matters even though the equipment is not the main problem on the rapid arrivals.

The test passed. This is an opportunity for adaptation under a known equipment change. The learner in [CL060](../cl060_equipment_memory/README.md) has to infer the equipment without knowing its angle. The three settings share identical controls within each action, an onset was reissued many times and all inputs are historical. Changing the blade cylinder's orientation and its compiled inertia models a fixed attachment, with no physical slippage or changing gripper pose. Cost was 100.44 CPU seconds for 3,089 trials.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional repeats regenerate timing metadata
# for slot in 0 1 2; do .venv/bin/python -m scripts.continual.blade_rotation "$slot"; done
.venv/bin/python -m scripts.continual.rotation_score
.venv/bin/python -m pytest -q tests/test_blade_rotation.py
```
