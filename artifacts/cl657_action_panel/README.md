# CL657 · Six control choices shared most failures

[Protocol](PROTOCOL.md) · [Trial](../../scripts/continual/action_panel.py) · [Audit](../../scripts/continual/action_panel_score.py) · [Results](results.json)

Query the learned effect memory at each of three directional preferences. Compare direct joint control with the practiced arm and the same controller adapting its inverse on each new encoder reading, starting each attempt from the same practice prior. Reproduce CL640 exactly on CL510 for the original direction. Only the archived rolling comparator reissues stored commands. The two subsequent [CL586](../cl586_paired_rosters/README.md) panels use other launches and the same alternatives.

| Panel | Decisions | Original legal / stable | Best possible legal / stable | Original faults stably rescued | Decisions with a different legal bit |
|---|---:|---:|---:|---:|---:|
| CL510 | 93 | 60 / 52 | 70 / 61 | 3 | 21 |
| CL488 | 122 | 88 / 81 | 97 / 88 | 4 | 24 |
| CL523 | 66 | 40 / 36 | 44 / 40 | 2 | 9 |

The maximum uses hindsight, with one action required to succeed at all three heights for stability. Fewer than five stable rescues on CL510 and fewer than three on CL523. No selector fitted. Verified all 281 sets of nominal commands and the original direction on CL510. Run `python -m scripts.continual.native_batch action_panel 0 1 2 3`, repeat with 4–7, then `python -m scripts.continual.action_panel_score`. Primary implementation and verification, 219.28 CPU seconds.
