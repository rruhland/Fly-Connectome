# CL1892 · A motor that learns how much speed the last ball lost

**Practice 74 → 86, held 190 → 182.** The new lesson hurt most on the livelier ball panel. A constant matched the reference total and displaced five pairs. Do not promote this readout.

## What the learner sees

Retrieve the last earlier trial resembling the three preparation responses and neutral references. [CL1820](../cl1820_context_reuse/README.md) estimates apparent speed on each side of the first visual low relative to the paddle. Store the resulting ratio only when available. On the next drop, use its square times the current public approach speed as an estimate of ball speed after two passive rebounds. The vertical shortfall to a 45 mm rise modulates a learned change in the direct joint rate requests. The estimate deliberately ignores paddle motion at the two collisions. Missing lesson leaves motion unchanged.

Twenty parameters use forecast lead, preparation pose, speed shortfall, current estimated body response and previous velocity. [Practice](../../scripts/continual/speed_shortfall_fit.py) on the first 48 [CL1880](../cl1880_rim_authority/README.md) drops, eight histories of six. In 24 rounds apply 12 paired random perturbations per round. Rank by height, speed, streak, timing sensitivity and movement cost with an extra loss penalty. No backpropagation. 31 usable exercises. Keep the existing within-drop encoder updates. [Test](../../scripts/continual/speed_shortfall_score.py) across the remaining 72, then [CL1882](../cl1882_depth_rescue/README.md) and [CL1884](../cl1884_short_flight/README.md), resetting experience every four drops. Chronological earlier lessons come from the original camera recordings, including after a movement change. The reissue updates mechanical motion and encoders. This does not verify closed-loop behavior with changed visual feedback.

## Transfer

| Set | Unchanged | Prior ratio | Gained / lost |
|---|---:|---:|---:|
| Practice 48 | 74 | 86 | 12 / 0 |
| Varied 24 | 36 | 40 | 4 / 0 |
| Switch 24 | 52 | 53 | 3 / 2 |
| Repeat 24 | 41 | 40 | 0 / 1 |
| Lively 24 | 52 | 40 | 0 / 12 |
| Short 24 | 9 | 9 | 0 / 0 |

Two extra [height checks](../cl1891_release_coverage/README.md) use independent memories on repeated seeds. +40 mm 12 → 12, +80 mm 9 → 8. First offer always unchanged. On practice, the 45 and 50 mm timing floors rose from 68 / 65 to 81 / 76 and measured rapid turns fell 49 → 45. These gains did not hold up.

| Held 120 | Changed tapes | Powers 45 / 50 mm | Timing floors | Open / pair / four | Measured / issued rapid |
|---|---:|---:|---:|---:|---:|
| Reset | 0 | 190 / 184 | 164 / 164 | 90 / 55 / 12 | 96 / 103 |
| Matched | 53 | 182 / 176 | 159 / 157 | 87 / 51 / 12 | 98 / 110 |
| Latest | 78 | 182 / 176 | 164 / 162 | 88 / 54 / 11 | 96 / 110 |
| Reverse shortfall | 53 | 178 / 173 | 156 / 156 | 91 / 44 / 12 | 96 / 108 |
| Constant .69 | 53 | 190 / 186 | 163 / 162 | 92 / 52 / 13 | 96 / 107 |
| Exchange earlier ratios | 52 | 181 / 176 | 161 / 160 | 87 / 51 / 12 | 98 / 109 |

Matched retrieved 59 lessons, gained seven powers and lost 15, displacing four openings and five pairs. Removing the best history left a loss of 11. Motion speed 19.8 → 19.9 degrees per second, measured jerk per speed 518 → 515 and 81 complete 500 ms tails .782 → .790°. The four lost openings still rose at least 88 mm. See [the speed audit](../cl1893_prior_lift_reserve/README.md). CPU 19.91 s fit and 51.38 s score. [Weights and search curve](fit.json.gz).

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/speed_shortfall.py) · [Tests](../../tests/test_speed_shortfall.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.speed_shortfall_fit
.venv/bin/python -m scripts.continual.speed_shortfall_score
.venv/bin/python -m pytest -q tests/test_speed_shortfall.py
```
