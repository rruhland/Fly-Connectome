# Online confirmation on 48 new starts

[Method](METHOD.md) · [Primary audit](audit-carry.json) · [All controls](summary.json) · [Verified 340](VERIFIED.md) · [Code](../../scripts/experimental/tt905_confirmation.py) · [Player and checkpoints](../tt937_public_player/README.md)

**Median 40.5, one immediate failure, 30 of 48 reached 30.** All assignments played live in order to arm failure from the end of [TT892](../tt892_fresh_adjustment/README.md), with both learning rules enabled and no intervening practice. The physical TT478 opponent answered 2,923 of 2,930 legal arm returns (99.76%, streak bootstrap 95% interval 99.54–99.91%). Counts persisted across opponent misses. Serves added zero. No score pooling with TT892.

```
  1  20 340  27  19  40  31  28  94   6  98 163
  0  78  30   6  41  10 186   1  87  22 122  55
105  32  81  18  19 141 232  46  52  76  27  31
 62   3  99  44   5  80 133   4   4  33  47  51
```

| Policy | Median | Compact | Lateral | ≥30 | Zeros | Legal | Replies | Live games |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Carried online | 40.5 | 57 | 31.5 | 30 | 1 | 2,930 | 2,923 | 48 |
| Frozen | 36.5 | 57 | 29.5 | 29 | 1 | 2,851 | 2,845 | 1 |
| Initially empty | 36.5 | 57 | 29 | 29 | 2 | 2,743 | 2,737 | 5 |
| Reset each game | 40.5 | 49.5 | 31.5 | 30 | 2 | 2,687 | 2,680 | 7 |
| Previous TT872 motor | 22 | 37.5 | 11.5 | 21 | 1 | 2,235 | 2,229 | 43 |
| TT553 stock | 1.5 | 1.5 | 1.5 | 0 | 14 | 184 | 179 | 48 |

All opening receipt hashes matched. Control reuse required command, activation and state checks. The primary ran for 3,653 CPU seconds across 67 points. Timing labels grew from 196 faults and 7,237 legal to 244 faults and 10,167 legal. Left selection records grew from 253 to 345. The movement banks and adjustment preferences stayed fixed.

The first 24 yielded median 30.5, one zero and 1,505 legal shots. Cold yielded 28.5, two zeros and 1,318. Of five first changes, three matched shots were saved and none lost. This passes the specified early transfer test. [Removing win or fault feedback](../tt933_label_actions/README.md) reversed different saves. One game in which both returned the first changed shot accounts for 152 of the 187 additional returns. The second half gave identical scores for carry and cold, median 46.5, no zeros and 1,425 legal. [Only one award](../tt939_online_difference/README.md) changed against frozen. Reset tied the overall median. TT892 had shown no early benefit over cold. These results demonstrate specific useful changes, with limited evidence about how reliably earlier learning speeds play.

All 2,978 deliveries had distinct incoming line records and were touched. Actual contact spanned −0.382 to 0.352 m laterally and 0.950 to 1.168 m vertically. Fourteen were below 1 m and none reached 1.25 m. Of 67 sampled support cells, 31 saw contact and 30 had a legal return. This measures a restricted part of the physical workspace. [Wider mixed play](../tt934_early_games/README.md) remains below target.
