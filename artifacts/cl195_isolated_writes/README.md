# CL195 · Both single wins and single faults transferred to different shots

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/isolated_writes.py) · [Score](../../scripts/continual/isolated_writes_score.py) · [Results](results.json)

The [CL194](../cl194_visual_mapping/README.md) boundary test drew nearly all of its earned observations from misses. With the original neutral stroke, the last recorded shot of each launch won just 1/23 vs 18/18 nonfinal shots. Take the first recorded shot per launch instead, 23 per roster. After one chosen action, freeze the mapping and score it on the other 23 launches with the opposite grip. Repeat in both directions. Compare to deleting that single update. Both signals passed the prespecified criteria.

| Source → probe | Signal | Requested hits before → after | Hits gained / lost | Legal before → after | Source launches with net gain / loss |
|---|---|---:|---:|---:|---:|
| Later → earned | Win | 3.08 → 5.12 | 2.94 / .90 | 6.54 → 10.17 | 15 / 3 |
| Later → earned | Fault | 2.96 → 3.99 | 2.47 / 1.43 | 5.88 → 7.23 | 18 / 5 |
| Earned → later | Win | 3.50 → 6.57 | 4.14 / 1.07 | 8.06 → 12.44 | 14 / 0 |
| Earned → later | Fault | 3.32 → 4.55 | 2.66 / 1.43 | 7.31 → 9.01 | 21 / 2 |

Mean counts per 23 fixed probes, conditional on the single observation. The 32 training schedules and alternate grip and goal directions reuse the same 46 launches. They do not multiply sample size. Win here means any legal return. On wins, knowing which side scored helped. Legality alone yielded 3.59 and 5.02 target hits. A fault gives only the legal bit. Reversing the image sign at write time reduced target counts to 1.15 and 2.67 for wins and 2.95 and 3.90 for faults. Some of the benefit after a fault survived inversion on the earned source roster. An earlier fully calibrated image model remained better on every primary comparison.

**Limits.** Learning an unknown relation between one visual dimension and a motor effect is a narrow mechanism. Contact skills, the neutral response and the visual representation were already available. Some individual writes hurt. On the later roster, fault updates improved opposite-grip target count in 2,072 of 3,966 repeated scenario and probe-goal combinations and hurt it in 941. At smaller twists the mean target benefit after a fault was as little as .02 and .07 in the two directions. Neutral changes ranged from −.21 to +.10. No propagation to subsequent rally states, camera shift or hardware. Test the mapping on separate complete games next.

Run `python -m scripts.continual.isolated_writes` then `python -m scripts.continual.isolated_writes_score`. Generating action pairs cost 6.99 CPU seconds including loading.
