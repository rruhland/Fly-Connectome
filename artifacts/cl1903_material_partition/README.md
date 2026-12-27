# CL1903 · Which earlier experience should the arm keep?

**Both setup and material mattered for prediction.** Matching the setup was worth 9.11 mm of mean absolute error on the last forecast residual. Matching material was worth 3.55 mm. With the available movements the two materials rarely needed opposite choices. Adding motion constraints erased the remaining gains even with hindsight.

![Exchange errors and the cost of selecting smooth movements](comparison.png)

## Exchange the lesson

Use [CL1902](../cl1902_repeat_damping/README.md) steady histories, two material laws for the same four setups. Exchange earlier lessons only at the same point in the sequence. Take the latest available residual from the selected history, including the latest earlier slot when the immediately preceding camera lesson was missing. Use the next cyclic setup for a mismatch. No future outcome. Force assignments in the grader. There is no privileged lookup in play. The setup comparison bundles body, camera and sequence of releases. Material is a paired physical intervention. Common support 36/36 timely later forecasts.

| Which factors match? | Current forecast plus earlier residual | Earlier observed height alone |
|---|---:|---:|
| Both | 6.66 | 6.38 |
| Setup only | 11.30 | 12.90 |
| Material only | 16.87 | 10.01 |
| Neither | 19.32 | 15.33 |
| Original forecast without a lesson | 27.58 | 27.58 |

Mean absolute error in mm against the next simulated rise, forecast before contact. Average each factor's effect across the two values of the other. For residuals, the setup advantage ranged from 3.16 to 13.04 mm and the material advantage from 3.01 to 4.50 mm after leaving out one target setup at a time. The material advantage increased by 2.18 mm when the setup also matched. For height alone, matching material helped by 5.92 mm and setup by 3.03 mm. Dropping one target setup reversed that latter comparison. The lesson depends on what quantity the controller stores. The uncorrected estimate often undershot on every body, so an improvement over reset is a weak test by itself.

## How often is identifying material worth an extra hit?

Allow a selector to see both results before choosing for every drop. Either make the same decision for the two materials or allow a different decision on each. Compare leaving the movement alone vs the full camera-triggered correction. A shared choice still permits different movement since the camera, encoders and available time can change. Exact public observation and command prefixes shared 22–24 recorded reads including 16 initial frames. The reduced forecast inputs were identical on only two pairs, both missing. The three pitch commands matched throughout on two unchanged pairs and one full pair.

| Hindsight endpoint choice | One rule per paired drop | Separate rule per law |
|---|---:|---:|
| Nominal 45 mm | 72 | 73 |
| Nominal 50 mm | 64 | 66 |
| Timing floor 45 mm | 67 | 68 |
| Timing floor 50 mm | 59 | 63 |

Only 190201 had a strict choice conflict at the primary threshold. No need to fit a separate material chooser on this evidence. Scores are sums over 48 offers and describe this particular pair of motor rules.

## Are any choices smooth enough?

[Additional plan](COST.md) · [Reissue](../../scripts/continual/material_partition_cost.py) · [Grades](motion.json.gz). Reconstruct the original five-joint tapes with each alternative's three pitch traces and recompute all 26 timing and height grades with the corresponding contact law. Broaden the set to eight, including the diagnostic exchanged lesson. Require no losses **on the individual release** at each grade. Each subsequent row adds a condition.

| Required | Two rules, shared / separate | Eight rules, shared / separate |
|---|---:|---:|
| Preserve every grade | 69 / 73 | 69 / 73 |
| No extra measured or commanded rapid turns | 63 / 63 | 63 / 64 |
| No worse measured jerk per speed, measured speed within 5% | 60 / 60 | 60 / 60 |
| No greater travel over 500 ms after expiry | 60 / 60 | 60 / 60 |

Original 60. Allowing the full set after turn limits yielded one extra through a different choice on 190223. The remainder disappeared at the jerk and speed check. These per-offer constraints are stricter than a panel-average motion check. No general impossibility result. Prioritize a different motor family with smoother recovery before asking what information is needed to choose between its movements. CPU .18 s for the exchange audit, 3.87 s for the motion check.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/material_partition.py) · [Tests](../../tests/test_material_partition.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.material_partition
.venv/bin/python -m scripts.continual.material_partition_cost
.venv/bin/python -m scripts.continual.material_partition_plot
.venv/bin/python -m pytest -q tests/test_material_partition.py
```
