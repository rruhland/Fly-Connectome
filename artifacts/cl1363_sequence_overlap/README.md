# CL1363 · Matching travel does not establish transfer

[Protocol](PROTOCOL.md) · [Offline reader](../../scripts/continual/sequence_overlap.py) · [Scoring](../../scripts/continual/sequence_overlap_score.py) · [Data](results.json) · [Instructions](../../docs/reconstruction/BOUNCE_CHECKS.md#compare-recorded-joint-movements)

For each sequence of three requests containing at least one change, compare all nine signed pitch increments and corresponding changes in the following encoder readings. Require one reference sequence to match within two encoder counts per component. Commands are relative to the starting reference. The first six commands give at most four complete windows. Require 20–50 ms between adjacent readings. Compared with [CL1360](../cl1360_command_overlap/README.md) these windows require actual prior commands and subsequent readings throughout. Counts of overlapping windows are descriptive.

| Compared with public Desk 65 | Request match | Also measured match | Opening matches on both |
|---|---:|---:|---:|
| Desk 65 leave one activation out | 232 / 297 | 130 / 297 | 43 / 70 |
| Parent | 103 / 548 | 37 / 548 | 0 / 124 |
| Earlier CL1339 | 106 / 561 | 30 / 561 | 0 / 128 |
| Practice and project | 121 / 538 | 30 / 538 | 0 / 128 |
| Same practice without projection | 119 / 504 | 32 / 504 | 0 / 124 |

Inside the learned readout, joint matches rose from 11 of 418 to 15 of 419 with projection. The complete activated history lost seven matches. Only one projected opening request matched. **The old recordings cannot validate how the physical arm responds to the new player at startup.** Both the commands and operating conditions can differ. The recorded player tended to lift early and simulation often dips before lifting, as previously observed in [CL1323](../cl1323_desk_motion/README.md). The contrast cannot isolate a plant error. Assess uncertainty under the new command patterns and compare whole movement prefixes before selecting a new motor. No new physical trial.

Run `python -m scripts.continual.sequence_overlap_score` with the pinned public real-bouncing commit locally. CPU 1.11 s.
