# CL2139 · Practicing for setups that the other movements miss

**Keep the original set.** Specializing new feedback movements to fill gaps in a population lost existing triple sequences. Retaining both earlier and new movements increased the total with hindsight. Choosing from them would still require evidence available before the action. [CL2141](../cl2141_memory_query/README.md) tests causal retrieval from the original seven.

## Independent repeat

The first [diagnostic screen](summary.json) used seed integers inside the training range despite a changed sampler. [Before repeating](REPEAT.md) we set a disjoint range, keeping the fitted weights and scoring unchanged. Use [the repeat](repeat.json) and [paired scores](repeat.npz) for all numbers in this table. Each row represents the same 384 wider, new simulated installations with six offers each. Counts start with the second contact and require simultaneous 45 mm rise and separation and upward speed >50 mm/s. Every miss and wait is included.

| Simulated limits | Available feedback functions | ≥1 | ≥2 | ≥3 | ≥4 | ≥8 | Lifts |
|---|---|---:|---:|---:|---:|---:|---:|
| 8 / 4 | Best single among original seven | 1049 | 287 | 93 | 33 | 0 | 1471 |
| | Original seven | 1085 | 311 | 122 | 49 | 1 | 1599 |
| | Replaced six | 1092 | 313 | 89 | 30 | 0 | 1528 |
| | Keep all thirteen | 1102 | 328 | 120 | 53 | 1 | 1632 |
| 12 / 6 | Best single among original seven | 1104 | 392 | 154 | 50 | 2 | 1730 |
| | Original seven | 1158 | 437 | 226 | 129 | 11 | 2112 |
| | Replaced six | 1176 | 452 | 194 | 107 | 11 | 2063 |
| | Keep all thirteen | 1185 | 465 | 227 | 137 | 12 | 2195 |

For the single, choose one motor for the whole dataset by pairs plus triples. For each group, choose the motor with highest **average training utility across those same six offers** per installation. Utility includes movement and holding penalties, so adding a movement can reduce a specific mark. Even selecting the largest achieved lift count separately after seeing every attempt, the replaced set reached 102 and 222 triples versus 138 and 251 with the originals. These are retrospective opportunities using unavailable outcomes. They give no causal performance estimate.

## Mechanism

Six trainable 48-parameter feedback functions and one fixed [CL2130](../cl2130_power_practice/README.md) reference. Optimize the margin over the best of the remaining functions within each sampled installation, with a small reward for absolute utility. Each evolution step evaluates 16 perturbations, holding the other six behaviors fixed. In both 96-generation pilots, the practiced group passed the opportunity threshold over its best single, 224 vs 191 and 313 vs 250 pairs plus triples. Both ran 400 generations. The body and ball respond throughout each trial. Each movement starts a new optical association and learns within an offer. No learning carries across offers here. The fast camera uses an approximation. Neither envelope is validated for physical use.

The [first screen](scores.npz) also lost triples to replacement, 105 vs 130 and 183 vs 202. Both screens use the same training. About 1,711 CPU seconds total including both evaluations and counting each fit once. All comparisons are offline.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/shared_practice139.py) · [Tests](../../tests/test_shared_practice139.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.shared_practice139 regular middle
taskset -c 0 .venv/bin/python -m scripts.continual.shared_practice139_screen
taskset -c 0 .venv/bin/python -m scripts.continual.shared_practice139_repeat
.venv/bin/python -m pytest -q tests/test_shared_practice139.py
```
