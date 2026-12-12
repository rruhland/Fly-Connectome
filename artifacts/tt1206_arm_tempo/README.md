# What delays the next swing?

On 18 of 19 earlier replies the incoming ball was still short of its table bounce at 1.15 s after the arm hit it. This is the [median interval between consecutive strikes by one player](../tt1190_human_cadence/README.md) in five annotated human matches. Even if the arm could hit immediately after the bounce, the median would still exceed that reference. The arm's own return takes a long time to reach the opponent.

| Median time in ms | Scheduled | Switching | Earlier | Corrected practice |
|---|---:|---:|---:|---:|
| Arm contact to far bounce | 696 | 734 | 744 | 719 |
| Far bounce to opponent contact | 231 | 165 | 181 | 215 |
| Opponent contact to near bounce | 413 | 449 | 344 | 431 |
| Near bounce to arm contact | 250 | 244 | 171 | 231 |
| Full arm interval | 1,594 | 1,644 | 1,450 | 1,502 |
| Touched / playable replies | 68/70 | 20/26 | 19/19 | 27/29 |

Full intervals and the last reaction time exclude untouched shots. The earlier legs include them. Medians need not add. [TT1188](../tt1188_switch_witness/README.md) measures the other player in the same alternating sequences. Measuring the arm here removes the opening flight and includes the new reply. These short panels use the original mounting. A faster partner by itself cannot control the outgoing arc. Test whether direct strokes can produce flatter legal shots without losing current wins. Measure both intervals and keep side, pace, height and depth diversity visible.

[Plan](protocol.json) · [Measurements](summary.json) · [Source](../../scripts/experimental/tt1206_arm_tempo.py). The first extraction included the serve in the list of arm bounces and failed the timestamp ordering check. Use the paid timestamps only.
