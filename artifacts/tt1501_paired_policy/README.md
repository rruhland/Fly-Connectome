# Learn where a movement improves on the ordinary stroke

On 72 historical arrivals, the cross-arrival rule improved the score from **24 to 31**. It recovered eleven and lost four. Training excludes each evaluated launch and its physical release from both the demonstrated movements and the examples used to evaluate them.

| Choice at swing onset | Total | Left | Right | Earlier | Mixed | Recent |
|---|---:|---:|---:|---:|---:|---:|
| Incumbent | 24 | 11 | 13 | 11 | 11 | 2 |
| Paired rewards | 31 | 16 | 15 | 16 | 11 | 4 |
| Require motor stability | 33 | 17 | 16 | 17 | 12 | 4 |
| Ignore context | 24 | 11 | 13 | 11 | 11 | 2 |
| Shuffle movement labels | 24 | 11 | 13 | 11 | 11 | 2 |
| Greedy local reward | 32 | 18 | 14 | 16 | 12 | 4 |

A training teacher compares each demonstrated stroke and the ordinary stroke on the same physical approach. Store +1 for a recovery, −1 for a displaced win and zero for a tie. The player takes one public camera and encoder observation at swing onset. Gaussian weights emphasize earlier observations near the current one. Subtract a penalty from each summed gain using the root sum of squared weighted differences with a 0.5 floor. This is a heuristic, not a calibrated probability. A demonstration needs two past gains and positive penalized value to replace the existing controller. The chosen trajectory uses direct joint rates. No simulator or teacher runs inside this choice.

The primary rule passed the historical criterion. The stability control led here despite [weak individual transfer](../tt1500_cross_arrivals/README.md) and saw overlapping evidence. The [new complete games](../tt1502_spinning_transfer/README.md) retained the prespecified primary rule.

[Protocol](protocol.json) · [Results](summary.json) · [Runner](../../scripts/experimental/tt1501_paired_policy.py)
