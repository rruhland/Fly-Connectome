# Do earlier repairs supply missing movements on later launches?

Adding 35 verified practice repairs put a prior success near four more historical misses. **The same 12 of 44 misses** had a legal return among the four nearest movements before and after coaching. The 24-example collection lost two recoverable misses and gained none.

| Available movements | Faults with a nearby example | At least five nearby launches | Faults recoverable in four attempts | Nearest saves / spoils |
|---|---:|---:|---:|---:|
| Balanced coverage, original 24 | 14 | 0 | 10 | 6 / 44 |
| Balanced coverage, 24 after coaching | 15 | 0 | 8 | 1 / 47 |
| Only the 35 repairs | 15 | 4 | 8 | 3 / 47 |
| All 572 prior wins | 19 | 10 | 12 | 8 / 22 |
| All 607 wins after coaching | 23 | 14 | 12 | 8 / 24 |
| Every earlier approach if repaired | 28 | 18 | Unknown | Unknown |

Use the same [130 unusual historical approaches](../tt1157_collection_transfer/README.md) from TT969 and TT994. Each four-movement batch takes the closest available drive from four distinct launches. Use the original +6 posture with encoder feedback and no timing shift. The [coaching archive](../tt1158_coached_archive/README.md) includes verified demonstrations acquired under different historical practice budgets. The last row gives only the possible proximity at these archived optical coordinates. No outcome is imputed.

The referee reproduced 130/130 historical originals. Of the 1,394 distinct additional trials, 602 overlapped TT1157 and agreed exactly. Counting both studies and deduplicating, 1,714 distinct pairs of a failed target and a prior movement covered only **16 of 44** failures with hindsight. These comparisons sampled a subset of all available movements. They apply to these archives, optical distance, timing and target posture. Neither experiment supports using nearest demonstrated motion in a live player. Historical simulation only.

[Plan](protocol.json) · [Trial matrix](trials.json.gz) · [Summary](summary.json) · [Source](../../scripts/experimental/tt1159_coached_transfer.py) · [Verification](../../tests/test_tt1155_practice_archive.py)

Run `.venv/bin/python -m scripts.experimental.tt1159_coached_transfer --core 1` in the same single-thread environment as TT1157. Verify the archive, exclusions, selection, response budgets and repeated awards with `.venv/bin/python -m pytest -q tests/test_tt1155_practice_archive.py`.
