# Online median 47.5 across 24 fresh complete streaks

[Protocol and controls](METHOD.md) · [Audited results](summary.json) · [Verified 232](VERIFIED.md) · [Code](../../scripts/experimental/tt892_fresh_adjustment.py)

**The first TT478 panel passed.** Seventeen streaks reached 30, none failed immediately, and the opponent answered 1,596 of 1,599 legal returns (99.81%). All 24 primary starts were played live in preassigned order under native physics. The 232-return rally passed independent native command and CAD verification. [TT905](../tt905_confirmation/METHOD.md) continues the same online learner on 48 disjoint assignments. Wider reach and the benefit of retained knowledge remain open.

```
10  32  232  16  30  151  48  18  200   1  47   21
78  20   42  61  58   68 103  42   69 126  19  107
```

| Policy | Median | Compact | Lateral | ≥30 | Zeros | Legal | Replies | Live games |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Carry timing and skill choice | 47.5 | 53 | 37 | 17 | 0 | 1,599 | 1,596 | 24 |
| Freeze both | 47.5 | 53 | 37 | 17 | 0 | 1,599 | 1,596 | 0 |
| Start both empty | 47.5 | 53 | 37 | 18 | 0 | 1,615 | 1,612 | 2 |
| Reset both each game | 44.5 | 53 | 32 | 17 | 0 | 1,505 | 1,502 | 5 |
| Previous TT872 motor | 31 | 41 | 24 | 14 | 2 | 978 | 976 | 23 |
| TT553 stock | 2 | 5.5 | 1 | 1 | 8 | 112 | 110 | 24 |

The motion library was identical across the four memory comparisons. Carry continued from TT872 with 172 faults, 5,638 legal awards and 187 movement records. It left with 196 faults, 7,237 awards and 253 records. Timing and left selection updated after actual observations and outcomes. TT888's preferences stayed fixed. Total primary CPU time was 2,037 seconds including command and state verification. The player completed 28 points. An opponent miss preserved the score, a serve added zero and an arm failure ended each streak.

Control reuse required matching all active commands, slow and left activation, and rebuilding each memory trace. The frozen controller reproduced every active command. All opening receipt hashes agreed. At the first differing action between carry and previous, 4 of 23 comparisons favored carry and 19 had the same legal outcome. Two rescues were opening shots. Later trajectories can diverge even after two wins. The [slow-release audit](../tt903_release_audit/audit-24.json) adds 11 slow corrections to the 165 recorded ordinary adjustments.

Earlier experience reduced mean absolute timing error from 0.112 to 0.106 controls versus cold. Reset gave 0.140. The first half scored 806 with median 31 compared with cold at 822 and 32. The only left skill activation in carry ended in failure on start four while cold preserved that return. **This panel provides no evidence of faster acquisition in play.** The change from median 31 in the first half to 64.5 in the second also occurred with frozen memory.

The arm touched 1,621 of 1,623 approaches. Actual touches ranged from −0.374 to 0.362 m laterally and 0.977 to 1.165 m vertically. Of 67 sampled support cells, 31 had contact and 30 a legal return. Only four touches were below 1.0 m and none reached 1.25 m. Coverage is a contact statistic affected by the player. The sampled support map does not establish dynamic reachability. The broader partner remains a separate challenge.
