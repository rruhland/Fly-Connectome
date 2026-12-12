# The average roll adjustment tied the speed-dependent correction

After inspecting TT1386 sideways misses, use its seven practice shots to fit the effect of wrist roll on outgoing lateral velocity. Fit each approach separately with at least ten interior examples, including failures. Six met this threshold. The estimated median effect was +4.11 m/s per radian. A second linear fit estimates the sideways exit at the selected stroke from onset camera velocity. Correct toward +0.30 m/s, with at most 0.12 rad change. The constant control uses mean predicted exit, adding about 0.098 rad. The training teacher labels departures. No departure information enters the direct policy.

| Condition | Practice | Other TT1303 | TT1280 |
|---|---:|---:|---:|
| Prior | 0/7 | 0/3 | 4/15 |
| TT1386 | 4/7 | 2/3 | 4/15 |
| Adjust for sideways speed | 4/7 | 2/3 | 6/15 |
| Constant adjustment | 4/7 | 2/3 | 6/15 |
| Reverse the speed-dependent correction | 2/7 | 1/3 | 2/15 |

The two positive adjustments earned the same awards on every non-practice case. **No evidence that input-dependent steering helped.** Stop this speed rule. Verify both movements [live](../tt1389_native_direction/README.md) and test the simpler constant control separately on different launches. No threshold or parameter retuning.

[Protocol and fit](protocol.json) · [Results](summary.json) · [Source](../../scripts/experimental/tt1388_block_direction.py)
