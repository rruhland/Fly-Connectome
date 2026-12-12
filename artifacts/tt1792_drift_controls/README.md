# TT1792 · Why did the ball drift on D?

**Both players reached the 4.5 s cutoff when wind dropped to nearly zero.** The TT1750 player still hit the rim when only the drive changed. The two interventions used the same release that failed in [TT1790](../tt1790_sustained_transfer/README.md). This is a post hoc diagnosis of one simulation.

| D release, wider stroke range | TT1750 table estimate | Original game estimate |
|---|---|---|
| Unchanged | 5 flights, rim | 7 flights, table |
| Near-still air | 13 flights, capped | 12 flights, capped |
| C drive, D wind | 7 flights, rim | 12 flights, capped |

We reduced the mean and gust amplitude from 0.57 and 0.28 m/s to 0.000010 and 0.000005 m/s. At the sixth contact TT1750's y offset fell from 84 to 52 mm. With near-still air, mean absolute rise error over the first ten flights was 23.40 mm for TT1750 and 38.80 mm for the game estimate. Both survived the full test. Some drift persisted under near-still air, with offsets up to 64 mm for TT1750. Wind aggravated an existing centering problem on this release.

The other intervention substituted C motor gain, torque, armature, polling period, drive time constant and backlash together. No player saw the perturbations or learned from bounce outcomes. The four replays provide no independent release replication.

[Plan](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1792_drift_controls.py) · [Audit and reproduction](../tt1790_sustained_transfer/README.md)
