# TT1950–54 · Can the arm tell when to replace its stroke?

The early selector saved five faults on 55 archived shots and preserved all 31 wins. **In 12 fresh complete streaks, the online selector saved one first changed shot and lost one.** Median 2 vs 2.5 for the original player. Keep TT994.

## Which lessons can help?

[TT1950](protocol.json) tested 13 whole strokes from [TT1947](../tt1943_active_practice/README.md) and the prior on 188 isolated native approaches. TT1430, TT1607 and TT1654 supplied 133 practice cases. TT1703 and TT1745 supplied 55 evaluation cases. Launches and release fingerprints were disjoint across sets and from the 13 lesson sources. At onset and six controls later, an alternative uses the same initial ball estimate and reference goals. Delayed execution skips the first six goals. We reproduced the previous onset awards.

At onset, 10/24 evaluation faults had an alternative win, vs 6/24 if delayed. Always applying the best possible alternative would still displace 18/31 prior wins at onset or 16/31 later. Waiting gave extra visual history but reduced the recovery opportunities.

[TT1951](../tt1951_supported_credit/protocol.json) removed practice cases where every action lost. An uncorrectable loss says little about which movement to prefer. The remaining 96 onset cases fit a kernel ridge score for each action. A covariance estimated from earlier paired outcomes shares evidence between actions. At a decision the player conditions on its own selected actions and public rewards since the start of the panel. A replacement needs score above .35 and an advantage above .05. The chosen movement issues joint rates directly. The score is a regression estimate. It can fall outside the probability range.

| Selector | Onset legal / 55 | Control six legal / 55 |
|---|---:|---:|
| Ordinary TT994 | 31 | 31 |
| Online | 36 | 32 |
| Freeze selector feedback | 34 | 31 |
| Include all practice rows | 34 | 32 |
| New wins only | 34 | 32 |
| New losses only | 35 | 32 |
| Shuffle practice outcomes | 30 | 31 |
| No paired experience | 24 | 27 |

The onset result passed the [historical comparison](../tt1951_supported_credit/summary.json). The panels had been studied and aggregate availability inspected. Each archived shot retains its original incoming history regardless of earlier decisions. In [TT1954](../tt1954_case_memory/summary.json), a miss on 12547 favored stroke 8 on 9761. That success and two earlier losses with stroke 13 were each pivotal in subsequently selecting 8 on 7346. These comparisons omit a single update while holding intervening actions and rewards fixed.

## Fresh live play

[TT1952](../tt1952_live_lessons/online/protocol.json) assigned 12 new starts per condition against TT1366. Carry the ordinary memory separately, updating on ordinary strokes. The three alternatives share the same learned stroke library. Cold lacks the paired value examples. Frozen disables only further selector updates. All use ordinary point openings.

| Complete play | Prior | Online | Frozen | Cold |
|---|---:|---:|---:|---:|
| Median | 2.5 | 2 | 2 | 1 |
| Total | 32 | 35 | 40 | 14 |
| Immediate faults | 0 | 0 | 0 | 0 |
| Partner physical replies | 32/32 | 34/35 | 39/40 | 14/14 |
| Replaced strokes | 0 | 12 | 13 | 12 |
| Multi-change returns | 7/17 | 11/21 | 15/25 | 0/7 |
| Repeated multi-change returns | 1/3 | 5/8 | 7/11 | 0/0 |
| Deep returns | 1/2 | 1/3 | 1/3 | 0/0 |

[TT1953](../tt1953_lesson_audit/summary.json) independently reconstructed decisions using a Cholesky factor and the public outcomes. All 17,606 commands were verified. The one matched save vs prior came on 9135. The loss was 9601. Both online and frozen saw a missed edge bounce on 15421. The defensive search reported no windows. The replacement serve began at seven and the player continued to nine. Counts include the opponent miss.

On 34 earned online approaches there were 19 lateral, 13 depth, 13 pace, 13 angle and four rise changes over [TT1544 thresholds](../tt1544_bounce_pressure/README.md). Three transitions were below every threshold, zero below a quarter of all thresholds. Twenty-five used a special brush, nine ordinary, zero brush fallbacks. The player won 22, with four misses, three estimated rim losses, two short, one wide and two other faults. The middle 80% of locations at bounce spanned −.289 to +.314 m laterally and .447 to .943 m in depth.

Only two decisions changed from the frozen readout on the same online inputs. Both choices failed on 15404. On 9601 the online player substituted stroke 13 and ended at three. Frozen kept the ordinary stroke and reached eight. Omitting either the opening game's earlier follow-up miss on 7816 or the stroke 13 win on 6240 restored the ordinary choice. Both positive and negative evidence mattered. Their effect on fresh performance was harmful here. This is one consequential change in a small sample.

[Practice](../../scripts/experimental/tt1950_stroke_windows.py) · [Selector](../../scripts/experimental/tt1951_supported_credit.py) · [Games](../../scripts/experimental/tt1952_live_lessons.py) · [Replay](../../scripts/experimental/tt1953_lesson_audit.py) · [Credit](../../scripts/experimental/tt1954_case_memory.py) · [Tests](../../tests/test_tt1950_stroke_windows.py)

Run the tests with project PYTHONPATH=.:src, EGL and one BLAS thread. To repeat the native check, run the TT1952 module with `witness` and the role name in a separate interpreter for each role. Run TT1953 and TT1954 in order to reproduce the comparisons. Keep the enrolled decks and their verification records.
