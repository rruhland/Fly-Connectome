# CL384 · Stronger openings, similar full games

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/live_consensus.py) · [Verification](../../scripts/continual/live_consensus_score.py) · [Evidence](results.json)

All players use the same 24 CL349 development starts. Five distinct demonstrations each drive their own reference from a common initial reading. Take the median command for each joint at every cycle. Active swing commands are still determined at the cue. Later optical readings can start recovery or update the next cue. The online versions fit two optical coefficients. The robust comparison smoothly weights each observation by 1 / (1 + (timing residual / 25 ms)²). It made 81 updates including all 24 faults. No new reward learning here.

| Motor and memory | Total | Median | Zeros | Best | Legal openings | Later contacts | Later legal |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL349 single frozen | 51 | 1.5 | 6 | 7 | 18/24 | 38 | 33/51 |
| CL349 single empirical | 55 | 2 | 6 | 12 | 18/24 | 47 | 37/55 |
| Median frozen | 46 | 1.5 | 2 | 6 | 22/24 | 36 | 24/46 |
| Median empirical | 46 | 1.5 | 4 | 5 | 21/25 | 34 | 25/45 |
| Median robust | 57 | 2 | 1 | 7 | 23/24 | 46 | 34/57 |

Openings include replacement serves. An empirical opponent miss preserved one return through the next serve. Both primary comparisons failed. The secondary robust comparison gained 11 over median frozen, +1 then +10 by halves and +5 excluding the largest gain. Against the earlier empirical single controller the difference was +2, split −7 then +9. The robust player lost only one opening but missed 11 later balls entirely and failed after another 12 contacts. New commands change subsequent replies. Reused starts preclude qualification.

The reactive opponent returned all 57 legal shots against robust, using first choice 56 times and index two once. There were 38 multi-axis changes, 17 consecutive. Lateral placement spanned −.394 to .421 m, pace 2.33–5.39 m/s, angle −18.59 to 18.03 degrees. This small sample does not establish 99% reliability or full coverage. Concurrent simulation policy p99 was 2.38 ms with 3 of 8,774 calls over 16.67 ms. Including the camera, p99 was 35.54 ms with 1,409 late. No hardware claim.

Use CL161 settings and run `python -m scripts.continual.native_batch live_consensus 0 1 2`, repeat with slots 4 5 6 for native replay, then `python -m scripts.continual.live_consensus_score`. All 72 games had exact public action reissue, independent feed reconstruction and native event, placement and scoring checks. Workers used 963.21 CPU seconds, 215.73 and 220.57 elapsed for play and verification.
