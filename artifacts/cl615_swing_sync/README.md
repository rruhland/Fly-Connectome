# CL615 · Synchronizing an ongoing movement after seeing a rebound

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/swing_sync.py) · [Analysis](../../scripts/continual/swing_sync_score.py) · [Results](results.json) · [Tests](../../tests/test_recall_credit.py)

The five immediate losses in CL586 occurred 1.10 to 4.92 ticks after their original crossing forecasts. Many successes also arrived late. This exploratory observation motivated a separate test on CL510. After the second rising inbound packet following a fall, interpolate the remaining cumulative commands to advance or delay by one or two ticks. Preserve the entire prefix. At the time of the decision, use the revised forecast, timing discrepancy and optical mapping of the public reference, encoder and intended joint motion. The trigger is a visible velocity reversal and can precede the physical bounce.

Fit the odd component of the change in legal award against these features by ridge regression. Use a common quadratic penalty estimated from the even component, floored at .02 per squared tick. Train on the paired nominal results of other launches only. The ball comparison omits pose, depth and tracking lag. The direct timing comparison rounds the revised camera discrepancy to the nearest available shift. The shuffled comparison permutes whole response vectors among other launches.

| Choice on 93 opportunities | Changed clock | Legal | Stable | Saved | Lost |
|---|---:|---:|---:|---:|---:|
| Unchanged | 0 | 69 | 64 | 0 | 0 |
| Learned | 59 | 70 | 63 | 2 | 1 |
| Ball alone | 56 | 69 | 63 | 2 | 2 |
| Reversed | 59 | 65 | 56 | 0 | 4 |
| Shuffled | 59 | 69 | 64 | 1 | 1 |
| Direct timing discrepancy | 23 | 70 | 64 | 1 | 0 |

Even with hindsight, timing could rescue five losses at nominal height and just one across all three heights. The learned change gained one and lost stability. Retire it. The native checker was first invoked while the second shard was still running. The completed run verified all five movements on all 93 opportunities.

## Exploratory overlap audit

[Join by launch and leg](../../scripts/continual/swing_coverage.py) · [Per-failure coverage](coverage.json)

Count an opportunity once if any single tested movement was legal. Stability requires the same movement at the original and ±1 mm heights. All methods used the same 24 terminal losses. These are hindsight counts, including offline teachers with privileged access. Different methods had different search budgets.

| Available moves | Nominal | Stable |
|---|---:|---:|
| CL515 including both delays | 14 | 5 |
| CL590 rotation | 5 | 2 |
| CL614 memory omission | 4 | 2 |
| CL615 timing | 5 | 1 |
| Union of these four | 14 | 5 |
| CL513 sampling teacher | 17 | 9 |
| CL565–566 nominal disk teacher | 20 | 14 |
| Union of all six | 20 | 14 |

Four losses had no legal candidate. All four missed contact originally. Six more had nominal rescues only. These counts rule out gains from a better selector alone on those uncovered opportunities with these candidate sets. They do not establish physical impossibility. The disk teacher also validated nine chosen movements on two intermediate heights. [CL616](../cl616_repair_map/README.md) tests their use on distinct inputs.

Under CL510 settings run `python -m scripts.continual.native_batch swing_sync 0 1 2 3`, then `python -m scripts.continual.swing_sync_score` and `python -m scripts.continual.swing_coverage`. Primary implemented and verified these comparisons. Recorded CPU time for the timing study 117.63 s.
