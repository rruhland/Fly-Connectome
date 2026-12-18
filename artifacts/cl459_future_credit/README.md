# CL459 · Changing the first return prevented some later losses

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/future_credit.py) · [Scoring](../../scripts/continual/future_credit_score.py) · [Evidence](results.json) · [Tests](../../tests/test_future_credit.py)

Following an independent proposal by table_redirect, intervene on the previous shot instead of trying to rescue every arrival. [CL405 fixed](../cl405_experience_attention/README.md) uses an alternating left/right retrieval key and a table of 70 demonstrations. Reverse only the opening key or set it to zero. Subsequent cues retain the original sign schedule, so reversing repeats the same sign on the first two attempts. These are internal retrieval settings, not guaranteed placements. The motor still commits at an assisted cue and has assisted recovery. No online updates here.

All 48 new complete games used fresh native responses and regenerated observations. Verified every command and independently replayed the native events. All 48 prefixes were identical to their controls through the first cue, with motion diverging on that tick. The first three rows below are played rosters on the same 24 historical launches. The others select between the original and opposite outcomes offline. They support a matched comparison because the fixed motor has no state across starts.

| Opening choice | Total / median / best | Zeros | Won second | Second saves / losses | First two awards | Second wins by half |
|---|---|---:|---:|---|---:|---|
| Original | 42 / 2 / 5 | 3 | 14 | — | 35 | 9 / 5 |
| Reversed | 57 / 2 / 7 | 1 | 16 | 5 / 3 | 39 | 9 / 7 |
| Neutral | 50 / 2 / 5 | 3 | 15 | 4 / 3 | 36 | 9 / 6 |
| Always positive | 50 / 2 / 7 | 3 | 13 | 1 / 2 | 34 | 8 / 5 |
| Always negative | 49 / 2 / 5 | 1 | 17 | 4 / 1 | 40 | 10 / 7 |
| Learned two awards | 49 / 2 / 5 | 1 | 17 | 4 / 1 | 40 | 10 / 7 |
| Learned immediate only | 51 / 2 / 5 | 1 | 17 | 3 / 0 | 40 | 10 / 7 |
| Shuffled two awards | 43 / 2 / 5 | 2 | 14 | 1 / 2 | 36 | 8 / 6 |

**Stop the learned preference.** Fit a unit ridge on the sign advantage from all other launch IDs using six scaled camera forecast features and an unpenalized intercept. It ties an always-negative opening and first-award-only training. Even perfect knowledge of the better of two keys would earn only 42 of 48 first and second rewards. All medians stayed at two. Reversing saved two immediate faults without losing one. This supports testing how actions shape the opponent's reply, with little room for improving the opening alone. Do not promote a fixed schedule on these results.

The physical rival replied to 57/57 and 49/50 legal shots respectively. The one missed reply preserved a count of one across the next serve. Full-loop p99 with rendering was 41.4 and 37.0 ms, policy p99 .67 and .63 ms. The complete loops exceeded 16.67 ms on 1283/8624 and 1168/8038 calls respectively. These games have no real-time guarantee.

Run `python -m scripts.continual.native_batch future_credit 0 1`, then slots 2 and 3, then `python -m scripts.continual.future_credit_score`. Primary implementation, 494.03 CPU seconds including replay.
