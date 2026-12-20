# CL674 · The expanded bank helped frozen play and hurt online play

[Protocol](PROTOCOL.md) · [Active games](../../scripts/continual/expanded_games.py) · [Verification](../../scripts/continual/expanded_games_score.py) · [Results](results.json)

The [CL673 primary expansion](../cl673_expanded_effects/README.md) advanced to live play against the reactive opponent. Each of four arms started the same first eight CL624 development games from the same launch deck used by [CL641](../cl641_follow_games/README.md). Practice IDs were outside the whole deck. Opening posture, assisted forecast, direction and ready recovery are unchanged. Joint commands respond to live encoder measurements throughout the return. The carried inverse uses its own past commands paired with their measured effects, irrespective of the outcome.

| Body model | Streaks | Total | Prior total | Median |
|---|---|---:|---:|---:|
| Carry | 1 1 3 2 1 1 3 5 | 17 | 20 | 1.5 |
| Reset | 1 2 2 3 1 1 2 8 | 20 | 13 | 2 |
| Frozen | 4 3 3 2 1 6 2 4 | 25 | 21 | 3 |
| Cold, same effects | 1 2 4 1 1 4 4 6 | 23 | 17 | 3 |
| Earlier rolling comparison | 4 1 11 3 0 1 2 3 | 25 | — | 2.5 |

Frozen gained two in each half and one after removing the largest improvement. Carry lost two then one against the original carry, and lost five then three to expanded frozen. Reset gained seven versus original reset and zero removing the best start. No early failures across the four new arms. Both main gates failed. Do not extend the expansion to a fresh roster or promote the frozen score to the standard result.

Native replay and public command reconstruction verified all 32 complete games. The opponent replied to all 85 legal returns. Of 17 replies in carry, 13 changed multiple dimensions and five repeated such changes. Sixteen used the first choice and one used index two. This sample cannot establish the target reliability or coverage. Carry's policy p99 was 1.68 ms, one of 2,889 calls above 16.67 ms. The full loop exceeded that deadline 249 times during parallel simulation.

Run `python -m scripts.continual.native_batch expanded_games 0 1 2 3` and repeat with slots 4–7 for replay, then run `python -m scripts.continual.expanded_games_score`. An initial runner attempted to read practice from the live output root before play. The corrected runner binds both archived paths during training. Recorded CPU 380.87 s.
