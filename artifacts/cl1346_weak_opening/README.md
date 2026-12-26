# CL1346 · Early success and negative transfer

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/weak_opening.py) · [Audit](../../scripts/continual/weak_opening_score.py) · [Results](results.json)

**The new motor made a powered return on all four first drops. Its best configuration scored 30 powered hits across 32 releases, including two consecutive pairs.** Only the version without prior flight evidence for pitch preparation achieved this. The underlying online optical, arm and wrist calibration still operate. With those flight lessons enabled the score remained 23, with no pairs.

Use [CL1345](../cl1345_drop_practice/README.md) on the [CL1343 fixed-grip panel](../cl1343_hand_release/README.md). The initial response estimate feeds the motor and the .55 rebound prior remains until the first current visual revision. Compare two pitch preparations. Vision uses initial calibration and relative wrist pose. Memory also retrieves previous flight corrections. The first traces are identical between those preparations with the same motor. Between motors the first setup and observations match until motion diverges.

| 32 releases | Old vision | New vision | Old memory | New memory |
|---|---:|---:|---:|---:|
| Powered seconds | 26 | 28 | 23 | 23 |
| Consecutive pairs | 1 | 2 | 0 | 0 |
| Total hits | 27 | 30 | 23 | 23 |
| Hits per room | 7,8,3,9 | 7,8,5,10 | 4,8,4,7 | 4,8,4,7 |
| Hits on first four starts | 3 | 4 | 3 | 4 |
| On six reversed offers | 3 | 4 | 3 | 2 |
| On four restored offers | 3 | 4 | 3 | 3 |
| Any third contact | 17 | 18 | 22 | 24 |
| Edge exits | 23 | 22 | 15 | 16 |
| Recorded image matches / 8 | 5 | 5 | 5 | 6 |

The new vision version gained singles on 134303, 134319 and 134324 and one follow-up on 134335. It retained the pair on 134330 but lost the single on 134304. The memory version gained 134319 and lost 134324. All activated on 32/32 releases with no held activations or sustained warnings. No triples. Median one. The passive initial drop is excluded and each powered hit requires upward paddle speed above 50 mm/s and rise of at least 45 mm.

**Motion cost.** On 22.57 matched seconds, the new vision motor increased rapid reversals from 1.33 to 1.42/s and median jerk per speed from 529 to 542/s² while median speed fell from 19.03 to 18.82. With memory, reversals increased from 1.64 to 1.85/s over 23.23 seconds. The new memory player reduced mean sideways speed from 196 to 148 mm/s vs new vision, yet lost seven powered hits. No universal replacement follows from these rooms. Recheck on changing grips and separate energy from lateral correction before promotion.

Run `python -m scripts.continual.native_batch weak_opening 0 1 2 3`, then slots 4–7. Use `python -m scripts.continual.weak_opening_score` with `online` and `vision` separately to regenerate both audits, then omit the argument to combine. Generation 357.09 and verification 123.33 CPU s excluding external processes.
