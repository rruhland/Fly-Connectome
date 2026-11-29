# Adapting to unfamiliar opening flights

This course changes the measured ball flight that first feeds the far paddle. Each launch lies just outside the original recorded-opening bounds on at least one position or velocity coordinate. The 64 recordings were randomly selected from 219 eligible candidates without testing their results first. The original arm, table, control, and continuously reacting physical opponent remain in use. The opponent continues to draw each of its first and later aims from the full original four-dimensional distribution. [Fixed measured releases and training ancestry](protocol.json)

| On the same first 16 new streams | Arm / opponent legal returns | Median | Games ending at zero | Best |
|---|---:|---:|---:|---:|
| Frozen after 48 earlier games | 37 / 50 | 0 | 9 | 16 |
| Frozen after 144 earlier games | 48 / 61 | 0.5 | 8 | 21 |
| Continuing to learn from the 144-game bank | 36 / 49 | 0.5 | 8 | 16 |

The original opponent delivered 13 legal first balls on these first 16 starts, enough to run the full course. Between the two frozen banks, five games lengthened and one shortened. On release 12832, the later checkpoint rescued a physically identical opening and went on to four legal returns. Its opponent answered. Active learning in the same first 16 produced 12 fewer total returns than the frozen-144 control, with no change in the result of any physically identical incoming ball. [All matched comparisons](results.json) · [Both native replays of 12832](shared-rescues.json)

Across all **64 distinct new openings**, the continuously learning arm made **268 legal returns**, the opponent made 320, the median was one and six games reached 15. The best reached 38 own and 39 opponent returns. Twenty-five games ended at zero, including twelve where the opponent never delivered a legal opening. Of 52 legal first deliveries, the learner returned 39. At the common deep plane it returned 176/181 ordinary wings, 82/91 ordinary centers, 10/38 low wings and 0/10 low centers. The four consecutive blocks of 16 scored 36, 76, 81 and 75 on different starts. Only the first block has a frozen same-start control. These observations establish a playable wider-opening course and a persistent low-shot deficit. [Full uninterrupted-game tapes](live.json.gz) · [Full-CAD 38-return replay](live-best.json) · [Final carried motor bank](live.npz)

The 64 online games used 688 CPU seconds for 517 seconds of physical simulation over 31,057 motor controls. All zeroes, missed first balls and partner failures are included.

## How often did the opponent actually answer?

The far paddle physically answered **all 268 legal arm returns** on these wider openings. Of the twelve starts without a legal far delivery, seven external feeding launches failed to land legally on the opponent’s side and the far paddle missed five legal feeds. On the ordinary 96-game course the far paddle answered 506/507 arm returns; on the other 96-game update schedule it answered 524/525. It also answered all 187 on the fresh held reuse exam. A miss by the opponent during an established rally is already rare. [Per-course referee and reply counts](partner-answers.json)
