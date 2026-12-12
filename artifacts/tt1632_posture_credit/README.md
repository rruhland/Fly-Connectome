# Can the player learn from the return it chose?

The incremental rule broke even on each historical panel. It made 20 substitutions on 40 earlier arrivals, saving three faults and displacing three wins. Six substitutions on the later 29 changed no awards.

A kernel ridge fit mapped camera and body readings and the current equilibrium to an estimate for each action. Similar offsets shared credit through a second kernel. The incumbent had separate credit and stayed active within 0.05 of the top estimate. The online rule adjusted later estimates by half the selected award residual, weighted by similarity. No unchosen outcome entered the updates. The cold rule kept the same initial preferences and learned only from selected awards.

| Action readout | TT1540 legal / 40 | TT1543 legal / 29 |
|---|---:|---:|
| Incumbent | 18 | 17 |
| Frozen | 18 | 17 |
| Incremental | 18 | 17 |
| Incremental without shared credit | 14 | 15 |
| Incremental with shuffled practice awards | 14 | 17 |
| Cold | 16 | 17 |

The test reuses [TT1631 physical records](../tt1631_posture_practice/README.md) after inspecting selection failures. The earlier evaluation trains on 82 mixed arrivals and the later evaluation trains on those 82 plus the 40 earlier arrivals. Launch IDs and releases are separate across each split. Each selected award comes from a matched physical trial. Later approaches remain those earned by the incumbent. These results support keeping the incumbent and do not establish an improvement in continued play.

[Protocol](protocol.json) · [Scores](summary.json) · [Runner](../../scripts/experimental/tt1632_posture_credit.py) · [Checks](../../tests/test_tt1630_equilibrium.py)
