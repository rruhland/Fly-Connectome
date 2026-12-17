# CL396 · Initial live gains largely disappear across changes

[Protocol](PROTOCOL.md) · [Agent](../../scripts/continual/live_axis.py) · [Replay audit](../../scripts/continual/live_axis_score.py) · [Results](results.json)

CL395 now starts from the observed joint posture, uses six ordinary motor commands and revises commands at tick seven. Replay checks every command from public history and the environment independently. Compare persistent evidence, current movement only, and archived CL328 frozen control. The stored CL328 summary field named frozen in this run means current-only. See `against_frozen` for the actual historical comparison.

| Starts | Positive panel, carry / current / frozen | Negative panel, carry / current / frozen |
|---|---:|---:|
| First | 0 / 0 / 0 | 0 / 0 / 0 |
| 2–8, same change | 4 / 2 / 0 | 7 / 2 / 2 |
| 9–12, ordinary | 3 / 5 / 5 | 3 / 7 / 4 |
| 13–16, change returns | 0 / 0 / 0 | 2 / 2 / 2 |
| Total returns | 7 / 7 / 5 | 12 / 11 / 8 |

**Failed.** The first panel gained no openings vs current-only during 2–8, and both panels tied on recurrence totals. Overall the memory saved four openings and displaced two vs current-only. It made 14 of 32 openings and 5 of 19 later offers. Current-only made 12 and 6. Both medians were zero. The earlier CL392 deliberate calibration plus short probe managed 25 total on this roster, median one. This development stress test uses the older table controller and changes between starts. Each player's later opportunities depend on its actions.

Run `python -m scripts.continual.native_batch live_axis 0 1 2 3`, then repeat with 4 5 6 7, then `python -m scripts.continual.live_axis_score`. All 64 games independently replayed and all six opening commands and input prefixes matched. 364.85 CPU seconds, 86.73 and 58.59 s elapsed. The 51 memory revisions took at most 8.44 ms. Across 5,690 cycles the carry policy p99 was 2.03 ms with two late calls. Under concurrent rendering, camera plus controller p99 was 53.33 ms with 1,048 late. Real-time operation remains open.
