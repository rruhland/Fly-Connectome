# CL2077 · Fresh complete matches at the edges of the measured launch range

**Median 5.5 legal returns. Nineteen of 24 past two, two immediate failures and a verified 41.** The player with all three across-shot memories frozen also achieved a median of 5.5 and got 20 past two. Neither player meets the target. The held high drive improved the median from five vs the earlier online arm. One long game more than accounts for the total gain. Keep the standard player unchanged.

### Results on TT2438

All starts, reserves and the comparison were [fixed before play](lock.json). [Allocation](../tt2438_cl2077_roster/allocation.json) · [Measured ranges](ranges.json). Only 19 historically eligible examples remained before using the earlier 5% extension at both ends of the measured ranges. Of the 24 selected starts, 23 were outside the original box along one component. Same generator, disjoint starts, no claim of arbitrary-match coverage. The arm gets public assisted optical packets, joint feedback and a further public view of the opponent. Each learner begins once. Between shots and starts, only the online players retain new observations. The two comparison histories are independent.

| Arm | Q1 / median / Q3 | Past 2 | Past 10 | Zero | Total | Best | Opponent fallbacks |
|---|---:|---:|---:|---:|---:|---:|---:|
| [CL2071](../cl2071_rival_renew/README.md) plus [held high](../cl2076_rival_balance/README.md), online | 3 / 5.5 / 8.25 | 19 | 3 | 2 | 180 | 41 | 3 |
| Same movement, all new writes off | 3 / 5.5 / 9.25 | 20 | 5 | 2 | 166 | 24 | 2 |
| CL2071 online | 3 / 5 / 8.5 | 19 | 4 | 2 | 177 | 34 | 1 |

Online counts in chronological order were 3, 7, 4, 2, 3, 41, 10, 24, 7, 14, 2, 0, 3, 0, 7, 5, 3, 6, 8, 8, 10, 1, 3, 9. Only one game reached 30 and none reached 100. Opponent misses keep the count. Replacement launches add nothing. Every completed game ended on the arm's own fault. Four unavailable starting feeds across three games were replaced with count zero for each player.

### Separating player changes from learning

* Relative to frozen, nine games were longer and seven shorter. The online arm won 14 additional returns, **−23** without the highest paired gain. At the first changed action on a matched trajectory it directly gained one legal shot and lost one. Later encounters may differ even after two successful shots.
* Relative to CL2071, eight longer and six shorter. Three extra returns overall, **−30** without the best gain. No direct rescues or displacements on the first changed action. The change of movement met the nominal median and total criterion, without sustained evidence.
* The first and last halves both had median 5.5. They gave +51 then −37 total vs frozen and +46 then −43 vs the earlier online arm. Frozen improved in the second half. There is no general inference from the order alone.

### What ended the matches

The online player contacted 199 of 204 shots. Nineteen of 24 failures followed a touch. Eight failures came in 48 wide drives. Four each came after waiting and while returning from another swing, three from front high arrivals, two on other high recoveries, two on openers and one on low drives. Both immediate failures occurred on the same two launches for all arms. The key question is how to get the right **direction and speed** at contact. Centering the ball on the face does not guarantee either.

The opponent replied to 180 of 180 legal shots including three fallback replies, and to every legal shot of the other players. Of 158 consecutive opponent replies within points, 108 changed sideways by over 20 cm, 84 changed depth by over 25 cm, and 96 changed longitudinal speed by over 1 m/s. Median time between those bounces was 1.74 s. The game used reactive play under native physics, with no advance filtering on whether the next ball could be won. The observed fraction of replies does not guarantee a 99% population rate.

The independent 480 Hz clearance check found no sampled intersection. Minimum online gap 9.48 mm vs 6.66 frozen and 10.26 earlier. Online measured jerk per speed 950 vs 962 and 961, rapid turns 4.62/s vs 4.87 and 4.91. These are mixed game histories. The policy timing on the shared CPU had median .10 ms but p99 60 ms and 356 of 21,432 reads late at 60 Hz. Full loop p99 70 ms. These are offline results with no claim of hard real-time delivery.

### Verification

All 72 independent action histories and native results were reissued. [CL2074](../cl2074_rival_speed/README.md) saved repeated rendering and opponent work during play. The independent witnesses regenerated the observations, outcomes and clearance without that optimization. After all 72 records were complete the play process logged EGL errors during renderer destruction at exit. All independent checks succeeded.

[Online clearance](clearance-carry.json) · [Frozen clearance](clearance-frozen.json) · [Earlier clearance](clearance-reference.json) · [Scorer](../../scripts/continual/rival_field77_score.py)

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_field77.py) · [Tests](../../tests/test_rival_field77.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_field77 allocate
taskset -c 0 .venv/bin/python -m scripts.continual.rival_field77 play
taskset -c 0 .venv/bin/python -m scripts.continual.rival_field77 verify carry
taskset -c 0 .venv/bin/python -m scripts.continual.rival_field77 verify frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rival_field77 verify reference
taskset -c 0 .venv/bin/python -m scripts.continual.rival_field77_score
.venv/bin/python -m pytest -q tests/test_rival_field77.py
```
