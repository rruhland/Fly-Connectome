# CL131 · The same incoming ball can require opposite wrist corrections

[Plan](PROTOCOL.md) · [Native trials](../../scripts/continual/grip_goals.py) · [Recount](../../scripts/continual/grip_goals_score.py) · [Results](results.json)

On each incoming shot, let an evaluator try seven direct joint movements at two opposite twists of the racket. If each twist has a winning movement but no movement wins at both, recognizing the grip can increase the achievable total. This contrasts with the earlier [mass experiment](../cl124_overlap_response/README.md), which found no such conflict for five other commands.

| Roster | Absolute twist | Conflicts for legal | For negative half | For positive half | Both endpoint shifts too, negative / positive |
|---|---:|---:|---:|---:|---:|
| 55 later | .06 rad | 4 | 12 | 7 | 8 / 9 |
| 55 later | .18 rad | 19 | 17 | 16 | 11 / 10 |
| 41 earned stand | .06 rad | 1 | 4 | 4 | 6 / 5 |
| 41 earned stand | .18 rad | 15 | 9 | 9 | 8 / 7 |

Both magnitudes have at least four target conflicts on average on each roster. The table distinguishes nominal awards from requiring that the same target survive both ±1 mm changes. Testing both sides uses the same underlying shots.

**A reusable relationship.** On the seven-action grid with .06 rad spacing, compare each neutral choice with actions available both before and after adding the known offset to compensate the twist. Among neutral wins on the 55 later shots, exact compensation preserved the same landing half on 482 of 500 matched pairs, vs 199 without compensation. On earned shots the counts were 290 of 298 vs 117. These repeated action pairs describe a response curve. They do not measure how quickly a player infers the offset.

All CL071 command tapes, nominal legal awards and endpoint awards on nominal wins were reproduced. No invalid starts. 5,690 native simulations including the neutral comparison, 150.88 worker CPU seconds after imports. The twist and length are changed at the archived cut, with previous motion held fixed. The two disjoint rosters were used in earlier work. No new full games.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Completed shards are skipped
.venv/bin/python -m scripts.continual.grip_goals
.venv/bin/python -m scripts.continual.grip_goals_score
.venv/bin/python -m pytest -q tests/test_grip_goals.py
```
