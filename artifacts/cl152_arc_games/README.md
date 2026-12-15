# CL152 · The prepared arc saved three returns directly in fresh games

[Protocol](PROTOCOL.md) · [Allocation](../../scripts/continual/arc_deck.py) · [Motor](../../scripts/continual/arc_games.py) · [Audit](../../scripts/continual/arc_games_score.py) · [Panel A](panel-0/results.json) · [Panel B](panel-1/results.json)

**The frozen high stroke saved a matched return on each panel. It missed the full retention rule because of an additional opponent miss.** These are two new disjoint 16-start native TT2260 panels on the 92 mm stand. Each pair began from the same assignment. Both policies used two external camera tracks, joint observations and public outcomes. The wrist image was passive. The new player added the [CL151](../cl151_arc_family/README.md) prepared arc and refreshed after six controls. TT2051 remained the opening stroke. All sequences ran through an arm failure with no online writes.

| Panel and player | Total | Median | Immediate losses | Best | High earned | Low earned | Opponent replies |
|---|---:|---:|---:|---:|---:|---:|---:|
| A original | 23 | 1 | 2 | 4 | 1/11 | 8/12 | 23/23 |
| A arc | 29 | 1 | 2 | 7 | 5/15 | 10/14 | 29/29 |
| B original | 29 | 1.5 | 3 | 6 | 8/18 | 8/11 | 29/29 |
| B arc | 33 | 2 | 3 | 6 | 10/19 | 9/13 | 32/33 |

Across both panels 52 → 62 legal returns and median 1 → 1.5, with five immediate failures in each condition. Four starts lengthened and 28 tied. Three first differences recovered a legal return from a failure, with no losses. On A these were 9438 and 12780, on B 11102. Seven additional counts occurred after the first changed stroke and depended on later arrivals. On 6396 both players scored the first changed return. The new player's fourth shot had a legal bounce near the table edge (ball center x = −.7803 m) and left the table moving downward at 3.56 m/s. The opponent missed. Count remained four on the replacement serve, rose to five on the next arm return and stayed five on the arm fault. Excluding that matched start gives 27 → 28 in B. Full scores retain it. The aggregate opponent rate 61/62 is 98.39%. Do not promote the arc as a qualified replacement.

## Verification and a cue failure

All 32 changed-player games were independently reissued with event, placement and count checks. Reconstructed the active stroke commands for both roles plus preparatory commands from public histories. Comparison initially halted on 10012 because the first differing command preceded the opponent hit. A transient inward camera reading after an outgoing ball started a 91-control preparation. The evaluator now flags this case and denies positive direct credit before opponent contact, preserving the early branch in the totals. Both players faced exactly the same far contact and bounce and both failed the return. All ten first differences had matching opponent contact and bounce. No change to the motor during testing. [CL153](../cl153_credit_cue/README.md) checks public timing and delivery range separately.

The allocator scanned 2,931 and 2,932 historical files. Worker CPU seconds for play and independent replay totaled 235.50 on A and 266.98 on B. To verify saved artifacts run the two scoring commands. The allocation commands below are only for an unallocated workspace at the original research checkpoint. The allocator intentionally rejects replacement of a recorded deck.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# .venv/bin/python -m scripts.continual.arc_deck 0
# .venv/bin/python -m scripts.continual.arc_games 0
.venv/bin/python -m scripts.continual.arc_games_score 0
# After the continuation rule passes
# .venv/bin/python -m scripts.continual.arc_deck 1
# .venv/bin/python -m scripts.continual.arc_games 1
.venv/bin/python -m scripts.continual.arc_games_score 1
```
