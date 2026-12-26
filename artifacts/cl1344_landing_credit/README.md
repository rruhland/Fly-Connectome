# CL1344 · Credit the landing instead of the launch

[Protocol](PROTOCOL.md) · [Update](../../scripts/continual/landing_credit.py) · [Audit](../../scripts/continual/landing_credit_score.py) · [Results](results.json)

**Using landing position reduced edge exits from 16 to 11 against recent retrieval alone. Powered hits tied at 24 with no consecutive pair.** The earlier visual calibration control scored 27. Keep the landing estimate for analysis only.

Compare four preparations on [CL1343](../cl1343_hand_release/README.md). Nearest reuses a flight correction from the closest compatible wrist view. Recent uses the latest compatible view. Both subtract the estimated incoming speed to learn a launch-independent correction. Landing uses recent retrieval and estimates the horizontal error one more interval after the second visible low by adding the low-to-low drift to its position. Divide by two flight intervals and the existing optical slope to estimate the required pitch correction. This assumes a similar future launch. Retain the previous partial-flight rule when a full pair is unavailable. All variants preserve pitch attribution from public encoders and use identical first traces.

| 32 offers | Vision | Nearest | Recent | Landing |
|---|---:|---:|---:|---:|
| Hits per room | 7,8,3,9 | 4,8,4,7 | 4,8,5,7 | 4,8,4,8 |
| Powered second contacts | 26 | 23 | 24 | 24 |
| Powered pairs | 1 | 0 | 0 | 0 |
| Hits on reversed / restored drops | 3 / 3 | 3 / 3 | 4 / 3 | 4 / 3 |
| Third contact including passive | 17 | 22 | 24 | 24 |
| Mean absolute lateral speed (mm/s) | 196 | 154 | 140 | 146 |
| Edge exits | 23 | 15 | 16 | 11 |

Relative to the nearest lookup, recent retrieval gained 134323 while landing gained 134331. Neither displaced an existing hit. Against visual calibration alone, landing gained 134324 but lost three singles and a pair follow-up. All four had three first-drop hits, all 32 activations, no activation on holds and no sustained warnings. All four had five public image matches across four measures.

Over 24.03 matched seconds vs recent retrieval, landing reduced rapid reversals from 1.71 to 1.62/s and jerk per speed from 578 to 555/s². Against vision alone, reversals rose from 1.35 to 1.48/s over 22.23 matched seconds. Median run one.

Run `python -m scripts.continual.native_batch landing_credit 0 1 2 3` and repeat with slots 4–7. Run `python -m scripts.continual.landing_credit_score` to combine. Append `landing` and `recent` separately to repeat each audit first. Generation 347.39 and verification 101.17 CPU s excluding external processes.
