# CL1133 · Redistributing infeasible movement changed the winners

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/joint_box.cjs) · [Generator](../../scripts/continual/joint_box.py) · [Checks](../../scripts/continual/joint_box_score.py) · [Results](results.json) · [Tests](../../tests/test_joint_box.py)

Replayed [CL1128](../cl1128_changed_ball/README.md) with the three current pitch increments projected jointly onto existing travel and rate limits. The metric comes from the conditional covariance of the existing direct readout. Only the present increment goes to the simulated body. An independent replay reconstructed the normal equations, verified the optimality conditions at the bounds and checked quantized output. Of 687 readouts with recall, 534 exceeded a limit and 240 changed quantized commands relative to independent clipping on the same history. With the shared estimate the counts were 703, 577 and 247.

| Prior and controller | Active second / 32 | Consecutive pair | Total hits | Preparation flags / 36 |
|---|---:|---:|---:|---:|
| Recall original | 23 | 5 | 32 | 6 |
| Recall projected | 22 | 4 | 30 | 5 |
| Shared original | 24 | 5 | 34 | 7 |
| Shared projected | 24 | 6 | 35 | 4 |

Recall lost 112808 and 112823. Shared gained 112823. Matched rapid turns per second fell from 2.00 to 1.85 with recall and 2.29 to 2.14 with shared. Measured jerk per speed shifted from 656 to 658 and 677 to 672. Recall added a preparation flag on 112804 despite a lower count overall. No held starts. Five missed releases in each condition. Median one, best five. Keep original control.

Run `python -m scripts.continual.native_batch joint_box 0 1 2 3` then `python -m scripts.continual.joint_box_score`. Generation 371.00 and replay 101.74 Python CPU seconds.
