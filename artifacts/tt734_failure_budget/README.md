# How much of the failure rate needs to change?

Across the three historical ordinary-drive panels, 72 of 938 incoming balls ended a streak. Under the simplifying assumption of constant independent failure risk, surviving 30 shots half the time requires failure probability at most 2.28% per shot. The aggregate observed 7.68% would need a relative reduction of 70%. Actual risks differ across openings, trajectories and opponents' shots. The milestone is measured on full games.

| Exclusive public classification at cue +10 | Receipts | Faults | Immediate faults |
|---|---:|---:|---:|
| Predicted flight over 8.5 ticks | 24 | 16 | 2 |
| Remaining predicted offset at least 60 mm | 96 | 39 | 9 |
| Remaining wide or early or late | 281 | 13 | 3 |
| Inside all thresholds | 537 | 4 | 0 |

The broader TT710 condition caught 22/24 faults on TT731 but consumed 115/245 receipts, exceeding the proposed 35% practice budget. Its timing, width and offset rules are diagnostic. They cannot be used to decide an earlier preparation without a predictor. The narrower union of slow and off-center arrivals covers 55/72 faults on 120/938 receipts, leaving little room for missed repairs or new losses. [TT735](../tt735_authority_budget/README.md) measures how much leverage the current teacher actually has there.

Even choosing with hindsight the best completed TT731 score per start among drive, carry and frozen gives a median of 10. These variants change openings, including re-serves. Across all three fixed-drive panels the first receipt failed 14/72 times. Beyond the first three, 50/752 failed. Both phases need substantial improvement.

[Original design](initial.json) · [Amendment](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt734_failure_budget.py). TT731 omitted the context field. We rebuilt it from public observations on every panel and checked equality with available earlier fields and all saved drives. No new simulation.

```bash
python -m scripts.experimental.tt734_failure_budget run
```
