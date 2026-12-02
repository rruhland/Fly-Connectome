# Did bounded practice transfer to a full-table opponent?

The arm made **one legal return in twelve games** under all three conditions. Eleven games ended with zero. The opponent legally delivered all twelve opening balls and answered the arm’s one return. The behaviorally important question was whether bounded practice had improved performance in new areas. All eleven deliveries outside the convex hull of the previous 32 games’ actual bounces were missed in each condition. That hull covered 14.6% of the receiving half of the table.

| Original stock arm and same 12 measured starts | Arm / opponent | Inside recent bounded practice footprint | Outside |
|---|---:|---:|---:|
| Frozen before 32 additional bounded games | 1 / 13 | 1 / 2 | 0 / 11 |
| Frozen after 32 additional bounded games | 1 / 13 | 1 / 2 | 0 / 11 |
| After 32 bounded games, updating through these full-table points | 1 / 13 | 1 / 2 | 0 / 11 |

Before and after bounded practice the two policies shared 12 literally identical received balls. The one shared success sent a different outgoing ball. Enabling online updates from the later checkpoint left all 13 received outcomes the same. The original learner had extensive shared prior experience, and the convex hull here represents only the additional 32 games. With just one payoff available during direct broad practice, this starting policy has few new successful examples from which to learn. [All paired data and per-region counts](results.json) · [Before bounded practice](before.json.gz) · [Frozen after bounded practice](../tt243_full_table/full.json.gz) · [Direct online course](active.json.gz) · [Resulting motor weights](active.npz)

The independently verified reactive opponent is able to deliver to all 35 center-grid targets in the calibration. The older TT37 law gave the same frozen bank 85 arm returns on the same twelve releases. The TT243 law changes where shots land, their spin, and their coming flight; a legal wide-table bounce can approach or travel away from the arm. In these games four of twelve opening flights lay beyond the fixed mount’s geometry for their entire duration, even granting perfect sensing and unlimited joint speeds. [Opponent comparison and actual landing plot](../tt243_full_table/README.md) · [Whole-flight mechanical exclusions](../tt244_fixed_stock_reach/README.md)

To test whether a gentler transition supplies actionable experience, the next comparison retains these same twelve training starts and opponent target quantiles while starting practice inside the observed landing area. It evaluates the resulting motor bank and the directly trained bank on 24 new measured releases under the full draw law. [Widening practice assignment](../tt247_progressive_table/protocol.json)
