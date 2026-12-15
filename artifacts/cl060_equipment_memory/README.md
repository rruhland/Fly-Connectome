# CL060 · Reward alone rarely switched the action

[Protocol](PROTOCOL.md) · [Memory and score](../../scripts/continual/equipment_memory.py) · [Per-step decisions](results.json) · [Tests](../../tests/test_equipment_memory.py)

Three earlier practice sessions gave empirical success rates for each of three actions on 87 historical inputs per session. Each step of evaluation chooses a movement from the weighted average of those rates and then reweights the three sessions by how likely the observed public award or failure was. No session identifier or change boundary reaches the player. The observation is always the chosen movement's own award. Each condition uses the [CL059](../cl059_blade_rotation/README.md) native outcomes at recorded onsets. Weighting is carried across starts, but a different movement cannot change subsequent inputs here.

| Policy | Later 55, legal / stable | Rapid 61, legal / stable |
|---|---:|---:|
| Carry | 153 / 122 | 85 / 51 |
| Frozen pooled or reset each launch | 154 / 120 | 86 / 52 |
| Wins only | 154 / 120 | 86 / 52 |
| Faults only | 152 / 118 | 83 / 51 |
| Cold greedy | 152 / 126 | 82 / 51 |
| Cycle after failure | 155 / 130 | 64 / 41 |
| Supplied pairing with generic likelihoods | 154 / 126 | 82 / 52 |
| Session identity and earlier preferences | 180 / 160 | 96 / 62 |

Totals sum six dependent orders using A → B → A with all different A and B from three settings. They represent 330 and 366 decisions with 55 and 61 unique input prefixes. Stable means legal at original and both 1 mm changes. The three subsets have distinct launches. All are development data.

On the primary panel the learner kept the ordinary movement for 314 of 330 decisions. It used only one of the two compensations. Its two extra stable returns both came on revisiting a previous setup, with no displaced stable wins. It lost a legal return overall. On rapid it gained one stable and lost two. The ordinary action's earlier success rates were 62%, 47% and 42%, so each award provides relatively little evidence about the sign of a change. The more discriminating actions risk costly failures and were seldom chosen. Stop this reward-only model. [CL061](../cl061_visual_recall/PROTOCOL.md) tests independent evidence from a camera before acting. CPU time for rescoring was 0.12 seconds.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.equipment_memory
.venv/bin/python -m pytest -q tests/test_equipment_memory.py
```
