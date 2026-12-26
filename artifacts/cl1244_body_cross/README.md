# CL1244 · The effect of rotating stored responses depended on the body

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/body_cross.py) · [Checks](../../scripts/continual/body_cross_score.py) · [Results](results.json)

Repeat [CL1242](../cl1242_separate_start/README.md) with only the simulated shoulder and elbow responses exchanged within each room. Combine the two halves by actual actuator order. Each row below has 32 simulated releases across the same four rooms plus four holds. The reference uses the varied table prior. The personal condition adds seven earlier physical activations and restores the original covariance. The cyclic control assigns elbow to shoulder, wrist to elbow and shoulder to wrist. All update during setup and play. Only the evaluator knows the body order. The initial passive impact earns no credit. A powered hit needs over 50 mm/s upward speed and at least 45 mm rise.

| Actuator order | Initial fit | Powered second | Through third | Through fourth | Total powered | First pairs / 4 | Final two pairs / 8 |
|---|---|---:|---:|---:|---:|---:|---:|
| Native | Table | 28 | 14 | 2 | 47 | 2 | 6 |
| Native | Personal | 29 | 16 | 4 | 50 | 2 | 7 |
| Native | Cyclic | 27 | 14 | 2 | 45 | 2 | 5 |
| Exchanged | Table | 29 | 15 | 1 | 47 | 2 | 5 |
| Exchanged | Personal | 26 | 14 | 1 | 44 | 1 | 5 |
| Exchanged | Cyclic | 29 | 16 | 4 | 53 | 3 | 6 |

**Relative to the personal mapping, rotation cost five hits in native order and gained nine in exchanged order.** By room the change in that advantage was +2, +3, −1 and +10 hits and +1, +1, 0 and +2 pairs. Both passed the directional screen even excluding the biggest contributor. Room still mattered. The cyclic assignment differs from the exact exchange. Never rewire physical axes based on this.

Every first difference in pitch command between personal and cyclic was on the first release at index 4–6 with identical previous observations. Checked setup command equality and changed encoders across orders, then independently reconstructed online fits, bounded commands, motion and scoring. One missed start per condition. No starts on holds. See [CL1245](../cl1245_setup_match/README.md) for motion and displaced wins within each order. The top-level statistics in results.json cover only the new runs, orders combines these with CL1242. Previously examined environments, no new hardware data.

Run `python -m scripts.continual.native_batch body_cross 0 1 2 3` and `python -m scripts.continual.body_cross_score`. Python CPU 537.82 s generation and 174.73 s verification excluding Node and final aggregation.
