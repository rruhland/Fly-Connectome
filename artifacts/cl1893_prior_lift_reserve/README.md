# CL1893 · A soft opening can mask later work

**Most of the lost lifts in CL1892 followed a slower first movement.** A memory of earlier paddle speed recovered ten of the lost powers in a diagnosis on the same recordings. The net two extra powers disappear after omitting the strongest history. Keep the reference player and the primary score.

Four [lively](../cl1882_depth_rescue/README.md) drops lost 11 powers at the first eligible strike despite high enough rises. Speed in mm/s and rise in mm on the new path from [CL1892](../cl1892_speed_shortfall/README.md).

| Drop | Reference speed | Changed speed | Changed rise | Lost powers |
|---|---:|---:|---:|---:|
| 188202 | 90 | 45 | 102 | 2 |
| 188204 | 82 | 43 | 88 | 2 |
| 188206 | 65 | 34 | 125 | 4 |
| 188216 | 54 | 27 | 100 | 3 |

The diagnosis uses the [CL1862](../cl1862_arc_balance/README.md) optical blade speed estimate for the second apparent low of the **earlier** matching reference drop. Use the altered movement only if this estimate is at least 120 mm/s. Missing evidence leaves the movement unchanged. Require chronological identity with the earlier ratio lesson. Simulator speeds are grading data only. Previous camera movies are held fixed across counterfactuals.

| Rule on 120 held drops | Changed | Consecutive powers at >0 / 25 / 50 / 75 / 100 mm/s | Active at 50 | Timing floors 45 / 50 mm |
|---|---:|---:|---:|---:|
| Reference | 0 | 213 / 203 / 190 / 168 / 123 | 200 | 164 / 164 |
| Earlier ratio | 53 | 218 / 209 / 182 / 161 / 121 | 202 | 159 / 157 |
| Any speed estimate | 51 | 218 / 209 / 182 / 161 / 121 | 202 | 159 / 157 |
| Faster estimate | 31 | 218 / 209 / 192 / 166 / 119 | 205 | 162 / 161 |
| Slower estimate | 20 | 213 / 203 / 180 / 163 / 125 | 197 | 161 / 160 |

All columns require uninterrupted rises of at least 45 mm before expiry, excluding the initial contact. Only the active column continues counting qualifying hits after an under-speed contact, as in [CL1875](../cl1875_flight_support/README.md). The official count uses strictly greater than 50 mm/s and stops at the first miss. The extra active count on lively drops alone for reference vs earlier ratio is 52 vs 51.

With the faster estimate filter, held gains seven and losses five, one opening and two pairs displaced. Five-axis measured / issued rapid turns 96 / 107 vs 96 / 103, speed 19.82 degrees per second, jerk per speed 516 vs 518, 500 ms tail .787° vs .782°. Practice 80 vs 74, later 72 offers 135 vs 129, lively 48 vs 52 and short 9 vs 9. Extra matched heights 12 vs 12 and 8 vs 9. This is a post hoc diagnostic. CPU 5.50 s for the archived replay.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/prior_lift_reserve.py) · [Tests](../../tests/test_prior_lift_reserve.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.prior_lift_reserve
.venv/bin/python -m pytest -q tests/test_prior_lift_reserve.py
```
