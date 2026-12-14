# CL011 · One award per arrival across a rapid → deep → rapid switch

[Protocol](PROTOCOL.md) · [Every choice, control and file hash](results.json) · [Learner and evaluator](../../scripts/continual/one_pass.py) · [Tests](../../tests/test_one_pass.py)

**The six available movements limit what learning can accomplish.** Even picking the correct stroke in hindsight covers only 18 of 63 arrivals at nominal height and four at all three heights. The unchanged TT2051 option already covers all four. Stop this selection rule.

We reused the six initial options of [TT2312 and TT2313](../tt2310_rapid_practice/README.md). Each movement is a whole sequence for the current camera and joint context. The learner estimates success for each option by weighting earlier outcomes by context similarity. Fourteen TT2260 practice cases yield 80 initial observations after excluding the four corrections' own source trials. Two options are base movements. All policies have the same movements and public feature scaling. Cold starts without outcome memory.

At each subsequent arrival the learner sees a public camera and joint vector, selects one option, and observes just that option's legal bit. Tests flip all unselected results and height grades to check that choices remain identical. Recorded states are fixed across choices. These are isolated actions in a simulated sequence of contexts. A selected failure does not erase later historical arrivals, and wins do not generate new incoming shots. No streaks can be inferred.

| Memory | A → D → B wins / 63 | Paired | B → D → A wins / 63 | Paired |
|---|---:|---:|---:|---:|
| Carry both outcomes | 9 | 2 | 9 | 2 |
| Frozen after practice | 8 | 2 | 8 | 2 |
| Cold online | 9 | 2 | 7 | 1 |
| Reset to prior each block | 8 | 2 | 8 | 2 |
| Update on wins | 8 | 2 | 8 | 2 |
| Update on faults | 6 | 2 | 9 | 1 |
| Uniform context weights | 6 | 2 | 8 | 2 |
| TT2051 throughout | 10 | 4 | 10 | 4 |

A is ten TT2280 low arrivals, B ten TT2290 low arrivals, D 43 TT2102 deep alerts. All blocks and practice have disjoint launch IDs. Launch 11911 has two arrivals within B. Reversing the rapid blocks measures sensitivity to order on the same 62 launches. It cannot supply an independent replication. A paired win requires the same movement to win nominally and with ±1 mm ball-height changes at stroke onset. CL010 shifted the ball earlier.

The full learner changed 24 and 21 choices compared with frozen memory. In each order it gained two wins and displaced one. Relative to cold, the respective gains and losses were 4/4 and 4/2. The first shot of each block failed for the full learner in both orders. First-five wins were 0, 1, 2 for ADB and 2, 1, 1 for BDA. Rechecking the first block with updates disabled before and after the deep block preserved two of two wins for A and four of four for B, adding one for B. This tiny probe uses already visited contexts. It provides little evidence on general retention.

At ≥4 m/s incoming longitudinal speed the six options cover 16 of 44 arrivals nominally. Carry earned seven or eight compared with eight for TT2051. The fast group here includes the deep drill and is distinct from CL010. Increased coverage through robust movement generation is the next priority before retesting online choice.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.continual.one_pass
.venv/bin/python -m pytest -q tests/test_one_pass.py
```
