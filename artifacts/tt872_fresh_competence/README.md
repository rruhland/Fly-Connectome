# Fresh online median 21.5 and two verified uninterrupted streaks

[Preassignment](METHOD.md) · [All scores, checksums and coverage](summary.json) · [Independent replays](VERIFIED.md) · [Audit](../../scripts/experimental/tt872_audit.py)

**The online player missed the median and immediate-failure goals.** Its [194 and 147](VERIFIED.md) were each confirmed with independent native command replay and full CAD clearance. They meet the single-streak requirement on TT478. Do not advance to confirmation.

The measured primary played all 24 fresh assignments in order. Continuous timing and movement memory began at the TT861 endpoint, with 148 failures, 4,686 legal awards and 164 movement records. It ended with 172 failures, 5,638 legal awards and 187 records. No TT865 updates entered this evaluation. Total primary play took 1,441 CPU seconds including command and state verification.

```
43   9  22   9  22  18  13   0   5  21  147  36
66  13  18  14 194  60  97   0   4  54   49  38
```

| Policy | Median | Compact | Lateral | ≥30 | Zeros | Legal | Replies | Live games |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Carry both memories | 21.5 | 32.5 | 16 | 10 | 2 | 952 | 949 | 24 |
| Freeze both | 21.5 | 32.5 | 16 | 10 | 2 | 952 | 949 | 1 |
| Start both empty | 20 | 32.5 | 11 | 9 | 2 | 920 | 918 | 8 |
| Reset both each game | 21.5 | 32.5 | 18 | 9 | 2 | 952 | 948 | 5 |
| Disable left skill | 22 | 32.5 | 19.5 | 10 | 2 | 960 | 956 | 1 |
| TT806 with carried timing | 13 | 43.5 | 6.5 | 9 | 4 | 1,164 | 1,159 | 21 |
| TT553 stock | 3 | 8 | 1 | 0 | 6 | 135 | 135 | 24 |

Controls reused a physical game only after reproducing active commands, slow and left decisions, then rebuilt their own update traces. All controllers had the same deck. On stock assignment 12808, the far contact and shot matched but the first near bounce differed slightly, by at most 7.1e−12 in the recorded components. Keep both scores and withhold any claim of exact pairing there.

## Learning and coverage

Carried and frozen scores matched in every game. One different timing decision on the final shot of start three led to a failure for both. The second half median increased from 19.5 to 43.5 in both conditions. That increase provides no evidence of within-panel learning. Carry versus cold in the first twelve gave 345 versus 361 total and no net first-change rescue. The acquisition gate failed. Across the full panel two first-change rescues distinguish carry from cold. The only use of the left movement under carry lost a same-delivery win relative to disabling it.

The arm touched all 976 incoming deliveries. Its 24 faults comprised 14 on its own half, six long, two floor, one table side and one fixture contact. The immediate misses were 6982 and 10355. The opponent answered 949/952, or 99.68%. On [start 22](carry-21.json.gz), a miss preserved eight. An unplayable feed still left eight. The next 46 legal arm returns brought the count to 54 before the arm failed.

Contacts spanned −0.371 to +0.360 m horizontally and 0.986 to 1.171 m vertically. Only three contacts were below 1 m and none were above 1.25 m. Of 67 independently supported cells, 28 had actual contact, 27 scored and 20 met the coverage criterion. Keep the [extended opponent](../tt873_extended_games/README.md) as a separate test.

## Reproduction

Use the [runner instructions](METHOD.md) and original protocol. Run `python -m scripts.experimental.tt872_audit carry 24` and repeat with locked, cold, reset, trio, prior and stock. Then run `python -m scripts.experimental.tt872_audit report`. Use the [replay instructions](VERIFIED.md) for the two independent witnesses. Checksums include timings, so use new directories for independent reruns.
