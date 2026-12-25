# CL1036 · Independent clocks changed wrist steering but earned the same hits

[Protocol](PROTOCOL.md) · [Rendering](../../scripts/continual/dual_clock.py) · [Controller](../../scripts/continual/dual_clock.cjs) · [Verification](../../scripts/continual/dual_clock_score.py) · [Results](results.json)

**Wrist delay error fell from 24.75 ms copying the side estimate or 17 ms assuming 50 ms to 3.25 ms measured independently.** The resulting roll commands differed on 13 of 24 drops vs copying the side and 12 vs the nominal assumption. All three conditions earned exactly the same 61 active hits, 14 pairs and 12 through contact four. Keep the estimator as a measurement tool.

| Session | Wrist mean, ms | Estimated | Side estimate | Tracked frames |
|---|---:|---:|---:|---:|
| 1 | 68 | 69 | 46 | 103 |
| 2 | 31 | 27 | 57 | 102 |
| 3 | 34 | 41 | 60 | 104 |
| 4 | 65 | 66 | 40 | 102 |

Apply [CL1035](../cl1035_wrist_clock/README.md) and CL1029's side estimator during the same 3.67 s startup movement. Render moving wrist views of a stationary wall throughout. The wrist exposure midpoint varies by ±3 ms about an independent session mean. There are four independent clock pairs, each reused across six fresh supervised releases plus a held descent. The same startup estimate is carried through changes of grip and camera views. All arms still learn steering and alignment from their own flight experience.

All three earned three pairs and two through fourth on four cold starts. Later 11 pairs and ten through fourth on 20 drops. Five common missed starts, no early commands, no activation during a hold. All seven lower-rebound pairs included five through fourth. The higher ball earned seven of each. No individual active count changed. Target band 11 vs ten in both controls. Over 28.07 common seconds, measured turns/s 16.71 vs 16.67 shared and 16.89 nominal, rapid turns/s 3.38 vs 3.38 and 3.46, jerk/speed 743 vs 731 and 743. Same two preparation flags. Passive opening, two-second simulation, median longest active run 2.5. No within-session change of the mean wrist clock and no physical validation.

Run `python -m scripts.continual.native_batch dual_clock 0 1 2 3` then `python -m scripts.continual.dual_clock_score`. 552.41 Python CPU seconds excluding Node.
