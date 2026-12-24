# CL941 · The arm recognized returning delays but lost two active strikes

[Protocol](PROTOCOL.md) · [Online controller](../../scripts/continual/drop_memory.cjs) · [Carry](../../scripts/continual/drop_memory.py) · [Replay](../../scripts/continual/drop_memory_score.py) · [Results](results.json) · [Tests](../../tests/test_drop_memory.py)

Keep CL902 as a reference. Prediction-based recall gained a pair on 90210 but lost a run through the fourth contact on 90205. Active contacts totaled 21 against 23 with a fresh fit per drop. The uniform mixture also earned six pairs and kept four runs through fourth. No evidence that adaptive recall improved play.

| Fit | Active second | Pair | Through fourth | Total active | Best | Reversals/s | Jerk/speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL902 restart | 7 | 5 | 4 | 23 | 6 | 15.17 | 752 |
| CL924 delay mixture | 9 | 5 | 3 | 23 | 5 | 13.32 | 642 |
| Recall | 7 | 6 | 3 | 21 | 5 | 14.83 | 700 |
| Uniform | 7 | 6 | 4 | 19 | 5 | 15.30 | 663 |
| Most recent | 7 | 5 | 3 | 19 | 5 | 16.66 | 677 |

Use public reference increments and quantized encoder differences to learn a separate eight-coefficient impulse response for each pitch joint during play. At the next activation retain previous fits and start a fresh one. At every exchange compare each fit's prediction with the encoder change before updating. Apply likelihood weights to the direct pitch readout. The two averaging controls preserve the same half prior mass for the current fit. All roles use the CL902 programmed empty calibration, visual estimate, support check and controller, with no calibration command data in the new fit. The first hit was passive, the observation window two seconds, and each player missed two drops with no premature starts or commands on held offers. Replay checked 965 new readouts and reproduced the commands.

**When recall happened.** Post hoc, group prior drops by the hidden delay only for grading. On the four activated drops after the mount change, the fraction of older weight on matching delays was 50%, 43%, 50% and 56% at the first readout. It reached 70%, 72%, 84% and 63% by the last readout before contact two, and 92%, 87%, 94% and 94% at the final readout. These are normalized within older fits, excluding the current fit. Matching delay took several movements. The first readout could not tell which older experience applied. Four dependent cases in inspected rooms do not establish transfer to a real gripper.

Run `python -m scripts.continual.native_batch drop_memory recall uniform last`, then the same with `drop_memory_score` and finally `python -m scripts.continual.drop_memory_score`. Recorded Python CPU 239.14 s, excluding Node.
