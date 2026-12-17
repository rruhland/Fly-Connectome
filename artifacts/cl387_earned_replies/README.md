# CL387 · Accumulated optical memory lost ground on matched opponent replies

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/earned_cuts.py) · [Trials](../../scripts/continual/earned_replies.py) · [Scorer](../../scripts/continual/earned_replies_score.py) · [Records](results.json.gz)

On CL384 trajectories hold fixed the actual opponent reply, incoming arm state and previous public history. Give each memory the same earlier observations, including those after hypothetical losses. Change only the memory used for the current stroke. The first condition is the actual online trajectory and the second is the trajectory of a frozen player with online updates computed alongside it. These are separate exposures to the same 24 launch cards. The numbers are legal / stable at ±1 mm.

| History used | Robust player replies (57) | Frozen player replies (46) |
|---|---:|---:|
| All earlier observations | 34 / 28 | 22 / 19 |
| Empty | 35 / 28 | 24 / 22 |
| Omit most recent | 34 / 28 | 22 / 20 |
| First only | 34 / 29 | 21 / 19 |
| Reset every game | 31 / 24 | 27 / 22 |

All three hypotheses failed. Full memory saved zero and lost one against empty in the first group, saved one and lost three in the second. Its latest update made zero net difference in each. Carry over reset gained three then lost five. Only one of 18 low replies was returned with full memory. These replies can overlap. Openings reproduced CL385 on the robust stream. Direct effects here cannot explain a whole-game advantage without accounting for how actions change which replies the player earns. Retire this optical update as a candidate for demonstrated continual improvement.

Run modules under CL161 settings. The captures from the previous session used `native_batch earned_cuts 0 1 2 3` (module renamed after capture with matching hashes). On resumption use `python -m scripts.continual.native_batch earned_replies 0 1 2 3` and `python -m scripts.continual.earned_replies_score`. The runner grades the factual branch first. The scorer restores names, checks the old scalar policy on all 151 offers and all five roles, confirms native factual contact and side. 1,607 branches, 346.77 CPU seconds for capture and 80.11 for completed interventions, 36.68 s elapsed for the latter. Excludes two stopped attempts fixing a call signature and an iterator that mismatched command histories.
