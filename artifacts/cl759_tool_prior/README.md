# CL759 · Earlier experience improved the opening, with no further gain from visual updates

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/tool_prior.cjs) · [Runs](../../scripts/continual/tool_prior.py) · [Audit](../../scripts/continual/tool_prior_score.py) · [Results](results.json)

**Stop this version.** The [table-motion prior](../cl758_table_tool/README.md) increased successful second hits from 13 to 19 in 24 starts. It added four second-third pairs with no losses, all on the slower camera condition, surviving removal of any single release. The updated and frozen versions won the same pairs. Mismatching the visual evidence added one more. By the fourth hit the updating version matched drift and the frozen version gained only one net. The fixed mean lost five near-Ready endings relative to drift. No retained bounce memory or robust behavioral gain from online visual learning.

| 12 fresh releases on both blades | Second | Pairs rigid / flex | Through fourth | Zero active | Active hits | Open | Near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| Drift | 13 | 9 / 2 | 6 | 9 | 38 | 3 | 6 |
| Fresh visual fit | 13 | 9 / 2 | 6 | 9 | 38 | 3 | 6 |
| Frozen mean | 19 | 11 / 4 | 7 | 5 | 51 | 4 | 1 |
| Mean with updates | 19 | 11 / 4 | 6 | 5 | 48 | 4 | 0 |
| Mean with delayed labels | 19 | 12 / 4 | 7 | 5 | 52 | 4 | 6 |

The mean of four separately learned transfer functions initializes the eight-coefficient CL743 visual residual fit. Frozen uses only the mean. Updated uses the same prior precision of 36 mm² as the fresh zero-centered learner. Mismatched uses the same marks but pairs each with encoder changes four reads too old. Each measurement is processed at receipt. All five retain independent updates of the three joint response estimates inside each drop. The past motions were driven by table actions, with extra simulated tool training and no bounce targets. Every condition uses the CL749 drift request, nominal Ready geometry, a 76 mm radius, a held start and supplied preview and timing assumptions.

| Median motion | First actual motion ms | Reversals / moving second | Jerk per speed s⁻² | Full-step writes across all starts | Post-expiry travel ° |
|---|---:|---:|---:|---:|---:|
| Drift | 333 | 17.0 | 802 | 562 | 1.41 |
| Fresh | 333 | 17.8 | 755 | 559 | 1.44 |
| Frozen mean | 300 | 17.4 | 745 | 614 | 1.58 |
| Updated | 300 | 16.6 | 727 | 600 | 1.71 |
| Mismatched | 300 | 16.3 | 750 | 591 | 1.40 |

Only three of the updated motor's 48 active impacts were within 20 mm of the 160 mm target. Median verification was 167 ms and first changed reference 233 ms everywhere. All releases activated, no early writes. There were no waiting-only tests. Every release used CL753 recurrent disturbance with assigned sign or zero. The last read at 2.000 s integrates motion to 2.033 s. At exactly 2.000 s the mismatched arm had 51 active hits and drift had two rises in band. See [cutoff audit](../cl765_cross_restitution/README.md). Open runs and incomplete settling prevent conclusions about duration, stable resetting, actual throughput or physical performance. No additional test of native table retention.

Generation about 376.64 Python CPU seconds excluding Node. Reconstruct the table prior without using any drop data before rendering.

```sh
python -m scripts.continual.table_tool_score fit
for k in 0 1 2 3
do
    python -m scripts.continual.tool_prior "$k"
done
python -m scripts.continual.tool_prior_score
python -m pytest -q tests/test_tool_prior.py
```
