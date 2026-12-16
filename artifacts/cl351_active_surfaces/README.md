# CL351 · The latest-only rule failed in active play

[Plan](PROTOCOL.md) · [Games](../../scripts/continual/active_surfaces.py) · [Replay](../../scripts/continual/active_surfaces_replay.py) · [Verification](../../scripts/continual/active_surfaces_score.py) · [Results](results.json)

All players carried the same center motor across 16 complete starts with six hidden blocks of learner-side damping. They used different development launches from CL350. A near-side material was approximated by changing the table damping according to ball position at each control interval. This is an altered laboratory condition. It leaves the opponent's internal model and far table unchanged. The player receives no intervention information.

| Rule | Block returns in order | Total | Zeros | Opening contacts | Opening wins | Later legal |
|---|---|---:|---:|---:|---:|---:|
| Latest | 0, 4, 0, 0, 1, 0 | 5 | 13 | 9 | 3 | 2 |
| All | 0, 2, 0, 0, 1, 0 | 3 | 14 | 8 | 2 | 1 |
| Frozen | 0, 7, 0, 0, 4, 0 | 11 | 12 | 6 | 4 | 7 |
| Fixed change | 0, 1, 0, 0, 1, 1 | 3 | 13 | 9 | 3 | 0 |

Blocks were 65, 24, 65, 53, 24, 53 with lengths 3, 2, 3, 3, 2, 3. Damping 24 is ordinary. Latest, cumulative and frozen made zero legal returns on the 12 changed starts each. Fixed made one on 53. The only second offer within a block that latest won came on the first ordinary block. Five latest games ended with fixture contact, five with floor faults, five short and one out. Stop latest-only. This study shows why the CL350 comparison may overstate transfer. It used already earned arrivals, whereas a player in a complete streak must first return an opening shot.

All 64 games were reissued and replayed. Across 183 physical bounces there were no mismatches between the applied and intended material. On latest, the median ratios of vertical separation speed to incoming speed at learner-side bounces were .908 ordinary, .803 at 65 and .805 at 53. The two altered conditions were close in this statistic. Each policy encountered two unplayable feeds and no opponent misses. The opponent returned all five latest shots, three with multiple changes. The sample is too small for coverage claims. Latest policy p99 was 1.49 ms, with 422 of 2,328 full camera loops over 16.67 ms.

Run `python -m scripts.continual.native_batch MODULE 0 1 2 3` with `active_surfaces` then `active_surfaces_replay`. Verify with `python -m scripts.continual.active_surfaces_score`. 311.79 worker CPU seconds.
