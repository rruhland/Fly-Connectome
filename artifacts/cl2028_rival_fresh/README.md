# Fresh complete matches near the limits of recorded launches

**Online median 4.5 vs 4 frozen.** A small gain from the existing continual learner under these conditions. Twenty-two of 24 scores were unchanged. This misses both the intermediate and final table targets.

| Same 24 starts | Total | Median | More than 2 | 10+ | 30+ | Zero | Best | Median before any overlap |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Online | 133 | 4.5 | 18 | 4 | 0 | 1 | 19 | 4.5 |
| Frozen | 126 | 4 | 18 | 4 | 0 | 1 | 19 | 4 |

- Online scores in order were 8, 2, 10, 5, 4, 3, 4, 5, 7, 15, 3, 1, 4, 2, 2, 5, 5, 2, 10, 0, 5, 9, 19, 3. Totals by six starts were 32, 35, 20, 46 vs frozen 32, 35, 18, 41. Three unplayable feeds were replaced without credit. The physical opponent answered 133/133 online legal returns. The audit flags two fallback choices. The match ends on the first actual arm failure.
- The learner received 148 usable optical updates on 157 offers. The underlying ordinary player revised 23 times. Those proposals can be superseded by the overriding drive or recovery. Final actions first differed in seven games at identical prefixes. Two strokes directly saved a legal return, in one-based matches 17 and 22, which added two and five returns overall. No displaced direct win. Excluding the larger change leaves +2. This is limited evidence, with only two different scores. The early [lateral opening](../cl2024_rival_open/README.md) never activated here, so it receives no credit.
- Native starts, observations, actions and results were rechecked. Separate 480 Hz geometry checks on 131,729 and 126,670 states found one intersection on both roles. In match 23, after nine credited returns, the wide stroke reached 0.353 mm into the table over three samples. The corresponding first-overlap totals are 123 and 116. No overlap-free qualification.
- 14 of 24 online failures followed contact. Nine finished on the arm's own half. Wide strokes had 21 legal returns from 28 tries, recoveries to the earlier motor 30/39. Together those account for 16 losses. High front returned 5/8 and opening 23/24. The strength of the other parts of the game will be obscured until the learner improves the return after touching the ball.
- Horizontal bounce position varied from −.351 to .402 m, depth .267–1.282 m, pace 2.31–5.31 m/s, angle −19.5° to 24.0°, with 98 multi-attribute changes. Check the [full distribution](summary.json) before generalizing. This is a responsive native simulation with assisted ball estimates and an extra overhead opponent image. The online player missed 279 command deadlines, median policy time .081 ms, 99th percentile 54.9 ms. Measured jerk per unit speed 1006 and rapid turns 4.88/s. No claim of real-time play with the physical arm.

## What was fresh

The original enrolling program failed before allocating any launch. It found 19 unused recorded launches against 40 required. The [pre-play amendment](EXPANSION.md) expanded each position and velocity limit outward by 5% of its previous span for enrollment only. The pool then held 859 measured launches before final duplicate checks. No alteration to the actual launch, physics, seeds or player. The [new deck](../tt2436_cl2028_roster/allocation.json) contains 24 assessment IDs and 16 reserved replacements. Every scored start lies outside **one** previous limit, 11 lateral positions, five lateral speeds, four longitudinal speeds, three heights and one vertical speed. The sample measures transfer to the edges. It cannot replace a population estimate on ordinary random launches.

## Reproduction

Keep both protocol and amendment. For a full historical enrollment reproduction use the checkout at this study's commit, without later rosters or any generated CL2028 outputs including the TT2436 allocation. The first command handles only the expected insufficiency of the old draw. A separate clean rebuild reproduced every deck field, source manifest, ID, seed, release and dependency value. The order of the 53 keys in the allocation file’s dependency object can differ because the historical allocator iterates a set. Compare parsed allocations and expect the associated file digest in ranges.json to follow the emitted order. Alternatively keep the supplied allocation, lock, expansion lock, sources and ranges files and skip the rebuild. Play and witness commands resume by game using verified inputs. Use a fresh proof cache for a new independent native replay.

[Protocol](PROTOCOL.md) · [Results](summary.json) · [Code](../../scripts/continual/rival_fresh.py) · [Tests](../../tests/test_rival_fresh.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and earlier artifacts in a separate checkout with this study’s generated outputs absent. Keep the protocol.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 0 .venv/bin/python -m scripts.continual.rival_fresh_rebuild
taskset -c 0 .venv/bin/python -m scripts.continual.rival_fresh carry
taskset -c 0 .venv/bin/python -m scripts.continual.rival_fresh frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rival_fresh witness carry
taskset -c 0 .venv/bin/python -m scripts.continual.rival_fresh witness frozen
taskset -c 0 .venv/bin/python -m scripts.continual.rival_fresh_score
.venv/bin/python -m pytest -q tests/test_rival_fresh.py
```
