# CL374 · Accurate tool observations were insufficient for better play

[Plan](PROTOCOL.md) · [Action](../../scripts/continual/tool_control.py) · [Scoring](../../scripts/continual/tool_control_score.py) · [Record](results.json.gz) · [Post-hoc diagnostics](tracking.json)

Replay 15 distinct second shots per setting after one unadapted CL373 stroke. Recompute the movement from the acquired CL368 player. Estimate how to undo the change in surface normal at its intended posture while penalizing predicted translation and joint motion. Execute bounded changes to five references. Preserve unreadable cases and check the frozen branch against every captured opening.

| Four changed settings combined | Contacts | Legal | Stable | Saved / lost | Legal after donor fault /18 |
|---|---:|---:|---:|---:|---:|
| Frozen | 60 | 40 | 28 | 0 / 0 | 13 |
| Scalar twist | 60 | 41 | 32 | 4 / 3 | 12 |
| Observed two axes | 58 | 40 | 29 | 6 / 6 | 12 |
| Reversed | 58 | 21 | 17 | 3 / 22 | 7 |
| Exact angles, diagnostic | 58 | 36 | 27 | 6 / 10 | 11 |

Stable requires legal at both ±1 mm as well. The pure-roll pair improved to 24 legal and 14 stable vs 18 and 12 frozen, while scalar achieved 22 and 16. Nominal play changed from 12 and 10 to 13 and 8 with one displaced win. Fail the four-setting comparison even with the exact angles. Stop the static joint correction.

Compared with the same frozen shot on the normal tool, the two-axis correction reduced median absolute elevation deviation from .090 to .040 rad and departure velocity discrepancy from .841 to .510 m/s. But normal speed discrepancy rose from .018 to .104 m/s and separation position discrepancy from 7.9 to 19.6 mm. These post-hoc comparisons cover 60 frozen and 58 corrected contacts. Correcting orientation at the commanded posture also changed execution and timing. New motor tests should measure realized speed, contact position and how much the shot can vary while staying legal.

Run `python -m scripts.continual.native_batch tool_control 0 1 2 3 4 5 6`, then modules `scripts.continual.tool_control_score` and `scripts.continual.tool_tracking`. 1,118 native branches in 52.20 s elapsed, 109.71 process CPU seconds in successful trials excluding compilers, scoring and a failed input redirect before simulation. These are reused development cards under simulated tool changes. No continual game or hardware claim.
