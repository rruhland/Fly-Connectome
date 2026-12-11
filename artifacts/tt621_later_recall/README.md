# Does late recall transfer to other later arrivals?

**Advance to complete historical streaks with TT553 on the opening.** On the 32 earlier TT609 later arrivals the mean readout saved 4048, 7376 and 7296, and lost 13371. The following return improved even with TT553 taking over after the five-tick intervention. The result just meets both the repair and prior skill gates.

| Controller | Current legal | Opponent answered | Following legal |
|---|---:|---:|---:|
| TT553 | 24/32 | 24/24 | 19/24 |
| Late recall on TT553 | 26/32 | 26/26 | 24/26 |

The [TT620](../tt620_late_transfer/README.md) subgroup motivated this separate historical test. The earlier experiment used a TT613 background and second offers. Here TT553 runs before and after the intervention on offers two through eight. The mean reference and public retrieval rule are identical. This time we allow the reactive opponent to answer and play through the following return or terminal result. The different responses create different following opportunities. All 32 original approaches and target arrivals matched. All four changed current outcomes passed independent native signed reissue with matching events, placements and clear geometry over 1,786 controls. The main comparison took 211.5 CPU seconds including prefixes. The panel was selected for practice, with 19 ordinary cases, ten selected for long prior success and three selected faults. It cannot estimate a full streak median.

[Protocol](protocol.json) · [Results](summary.json) · [Signed checks](signed.json) · [Policy](../../scripts/experimental/tt621_later_recall.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt621_later_recall "$i" & done
wait
python -m scripts.experimental.tt621_report
```
