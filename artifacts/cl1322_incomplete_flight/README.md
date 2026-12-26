# CL1322 · A missed return can teach the next attempt

[Protocol](PROTOCOL.md) · [Matched intervention](../../scripts/continual/incomplete_flight.py) · [Replay](../../scripts/continual/incomplete_flight_score.py) · [Data](results.json)

**Learning from the partial flight changed actual movement and sometimes kept the ball on the paddle longer. It did not add powered hits.** Keep the partial observations in CL1296.

In [CL1296](../cl1296_sliding_switch/README.md) and [CL1321](../cl1321_landing_bias/README.md), four of eight sessions retrieved a previous lateral lesson without a second visible low. Each of the four source attempts had only one actual contact. The player reused those lessons nine times. Re-run the four affected sessions with only that lateral update disabled. Eligibility uses public camera marks. Keep all other learning active. Confirm identical histories before the first retrieval in each session and a different actual pitch reference at that retrieval. The remaining sessions had zero such retrievals and are excluded from the table.

| On the same 32 releases | Omit incomplete lateral lessons | Learn from them |
|---|---:|---:|
| Any second contact | 27 | 28 |
| Any third contact | 15 | 17 |
| Powered second contact | 18 | 18 |
| Consecutive powered pairs | 3 | 3 |
| Powered hits | 21 | 21 |
| Mean absolute lateral speed after first contact, mm/s | 169 | 157 |
| Rapid measured reversals/s | 2.05 | 1.92 |
| Median jerk per speed, /s² | 655 | 629 |

For example, after the miss on 132131, the arm used the initial departure to change how it prepared for 132132. This produced six contacts instead of one. The next drop had five instead of two. Neither was a powered return by the existing speed and rise standard. In another session 129632 fell from five contacts to two. Mean lateral speed fell in three of four sessions. The first retrievals had four second contacts vs three, the same four powered hits and the same three third contacts in aggregate. Restored setups both scored eight powered hits. No offer changed powered score.

Motion covers 22.97 matched seconds. One activation was missed in each condition. The four held controls per method stayed inactive. Small selected development sample, no hardware trial or claim that partial histories always help. The comparison isolates enabling this learning channel including all later changes to experience.

Run `python -m scripts.continual.native_batch incomplete_flight 1 3 5 7` then `python -m scripts.continual.incomplete_flight_score`. Simulation 178.30 CPU s, verification 59.33 CPU s.
