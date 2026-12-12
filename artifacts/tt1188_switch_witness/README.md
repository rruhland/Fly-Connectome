# Native verification of rapidly changing shots

Rebuilt the native court, relaunched each point, reissued signed joint commands and regenerated each physical partner. Contact ownership, the full event history, targets, placements, awards and point endings matched on all 36 streaks. The original SO-101 paddle attachment has [known adjacent overlap](../tt1062_bounce_optics/README.md). This check concerns the simulated native score. It does not re-render cameras or certify the grip.

| Panel | Controls | Racket contacts | Four-contact windows | Median partner interval | Median incoming flight | Median time after bounce |
|---|---:|---:|---:|---:|---:|---:|
| [Scheduled](mixed.json) | 8,241 | 162 | 68 | 1.602 s | 658 ms | 250 ms |
| [Switching](switch.json) | 4,002 | 70 | 20 | 1.632 s | 695 ms | 244 ms |
| [Earlier](../tt1189_early_games/switch.json) | 3,530 | 64 | 19 | 1.623 s | 515 ms | 171 ms |

Use the [TT1190 timing definition](../tt1190_human_cadence/README.md) only on successive alternating racket contacts with one bounce per leg. The shorter incoming leg in the earlier condition leaves less reaction time. The partner's own interval also depends on the arm's outgoing shot. The earlier variant still has a substantially slower overall exchange than the human reference. The overlapping window counts are small and omit flights that the arm never touched.

[Source](../../scripts/experimental/tt1188_switch_witness.py) · [All scores including misses](../tt1187_switch_games/README.md)
