# CL2063 · An online gain on fresh matches, still six short games

**Median 4.5 on 24 complete starts. Best 23. No zero.** The new player with updates beat its matched frozen copy by 27 total returns and half a point of median. The previous online player scored 158 total, six more than the new one. Both got past two in 18 games. Keep the more accurate feedback for investigation. It is too early to replace the previous full player. No 30/100 milestone.

[Allocation](../tt2437_cl2063_roster/allocation.json) · [Input lock](lock.json) · [Ranges](ranges.json) · [Observer checks](public.json) · [Independent online replay](carry.json) · [Clearance](clearance-carry.json) · [Detailed comparison](summary.json)

| Player | Median | Lower / upper quartile | Past 2 | Past 10 | Total | Max | Illegal at start | Opponent replies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Online | 4.5 | 2.75 / 8.25 | 18 | 4 | 152 | 23 | 0 | 151/152 |
| Same player frozen | 4 | 2 / 6 | 17 | 2 | 125 | 17 | 0 | 124/125 |
| CL2028 online | 4 | 2.75 / 9 | 18 | 6 | 158 | 21 | 0 | 158/158 |

All scores in order, grouped by player

* Online — 10, 6, 9, 4, 5, 2, 6, 3, 23, 7, 11, 4, 2, 13, 1, 2, 8, 2, 5, 16, 2, 3, 4, 4
* Frozen — 10, 6, 6, 4, 4, 2, 4, 3, 17, 2, 4, 4, 2, 8, 1, 2, 5, 2, 5, 16, 2, 3, 4, 9
* Previous — 8, 12, 19, 4, 5, 2, 2, 13, 4, 4, 5, 5, 3, 15, 1, 2, 3, 2, 17, 3, 2, 3, 3, 21

Use the same measured launch envelope as [CL2028](../cl2028_rival_fresh/README.md) with 5% extension at both ends of six intervals. Of 819 eligible before fingerprint filtering, all 24 selected starts lie outside at least one former limit, especially lateral position. The 16 reserve releases were excluded from all prior decks as well. The roster measures challenging launches from this generator. It is not representative of every human opponent. Four starts needed six replacements before play was possible. One further unplayable feed came during a replacement after an opponent miss. Their official complete games remain in the sample. The online opponent missed after the eighth legal shot of game one. Credit remained eight through the reserve serve and the arm earned two more. One opponent fallback online and frozen, zero for the reference.

## Why the result changed

Carry [CL2053](../cl2053_rival_transit/README.md)'s forecast of later incoming observations across starts, the [CL2059](../cl2059_rival_glide/README.md) smoothly revised wide motor, and the fixed [CL2055](../cl2055_rival_restore/README.md) withdrawal. Continue the same ordinary optical updates as the old player. The arrival model made 176 new updates including failed returns, from a prior with 183 examples. The ordinary model made 168. Freeze both for the matched control. Neither is allowed the opponent target, joint ground truth, future observation, score or game index. The simulated public ball estimate and additional overhead opponent RGB input are assisted observations. This is not a camera-only physical rig.

Online went longer eight times versus frozen and shorter once. Net +20 even without the strongest game. Four six-game totals were 36/54/28/34 versus 32/34/20/39. Of 13 first action differences, **one** converted a previously failed matching shot. The rest of the net score can depend on changed future exchanges. There is no implication of 27 direct rescues or 24 independent histories. Versus CL2028 eight games went longer, eight shorter. The package cannot identify a single causal contribution of withdrawal, motion and forecasting.

High front was legal 7/12, rejoin 20/27, wide 33/39, low 10/13. Of the six endings with two or fewer, three were high front, two rejoin and one wide. All opening opportunities were legal. From 126 consecutive opponent pairs within points, 81 changed lateral bounce by over 20 cm, 73 shifted depth by over 25 cm and 82 changed longitudinal speed by over 1 m/s. Median interval between successive bounces on the arm's side was 1.74 s.

## Checks

All 72 native matches independently replayed including 873 opponent images and full public action regeneration. No unsupported actions or sampled table intersection. Across 148,973 online clearance samples the smallest checked gap was 10.20 mm vs 9.60 frozen and 2.07 for the old policy. Measured mean jerk per speed was 933 versus 935 and 965. Rates of rapid changes were 4.18/s, 4.06/s and 4.45/s. These figures depend on the shots played. Offline online-policy p99 timing was 61 ms on the shared machine, above one 60 Hz cycle. No physical or real-time claim.

Reproduction needs a point-in-time checkout through this study. Keep all earlier inputs, remove only the generated CL2063 outputs and TT2437 allocation in a disposable checkout, keep the protocol and provide a clean proof cache. Later allocation manifests would change the draw. Job order within each stream is fixed.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_stride63.py) · [Tests](../../tests/test_rival_stride63.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63_reissue
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63 allocate
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63 carry
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63 witness carry
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63 frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63 witness frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63 reference
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63 witness reference
taskset -c 0 .venv/bin/python -m scripts.continual.rival_stride63_score
.venv/bin/python -m pytest -q tests/test_rival_stride63.py
```
