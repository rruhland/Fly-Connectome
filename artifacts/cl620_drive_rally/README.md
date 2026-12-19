# CL620 · Continuous drive adaptation and recovery in complete games

[Protocol](PROTOCOL.md) · [Player and replay](../../scripts/continual/drive_rally.py) · [Audit](../../scripts/continual/drive_rally_score.py) · [Results](results.json) · [Tests](../../tests/test_drive_rally.py)

The synthetic interface scaled commands by .69, 1.31 or 1 and clipped each axis to the original .8 limit. The setting changed every 98 ticks, including recovery and replacement serves, with a predetermined starting setting per game. Only the harness and informed comparator knew the mapping. Each player used CL486's assisted camera cue, movement library, optical updates and recovery. The adaptive layer saw quantized encoders and its own commands after the initial public home. Actual mapped references were removed after home during reissue. Reference traces were used for evaluation.

Based on the mixing step in [FilterPy's interacting multiple model](https://github.com/rlabbe/filterpy/blob/master/filterpy/kalman/IMM.py), each hypothesis tracks a reference mean conditional on that gain. A moving command mixes .02 probability of switching to a broad prior. Gain inference uses the CL619 bounded follower. Reset clears the gain belief at each new game. Both adaptive players retain it across replacement serves and keep updating optical memory. The tasks are eight previously used CL523 starts in order.

| Compensation | Complete streaks | Total | Median | Zeros |
|---|---|---:|---:|---:|
| Carry latest belief | 3, 1, 2, 1, 0, 2, 2, 1 | 12 | 1.5 | 1 |
| Reset belief per game | 3, 7, 2, 3, 0, 2, 1, 3 | 21 | 2.5 | 1 |
| Uncompensated | 2, 0, 0, 0, 0, 1, 1, 0 | 4 | 0 | 5 |
| Informed | 6, 2, 1, 3, 0, 2, 2, 1 | 17 | 2 | 1 |

**Adaptation passed and carry failed.** Carry gained five and three over uncompensated in the two halves and six without the largest gain. It lost eight and one against reset. The same opening 9490 defeated all four arms. On 3119 the prior game ended with strength 1.31 and estimated 1.40. Carry started the next movement at 1.40 while actual strength was .69. A seven-return game for reset became one with carry. Subsequent incoming shots respond to changed behavior. Totals can differ even when the first changed motion wins for both players. The informed comparator is subject to clipping and is not a performance ceiling.

The first meaningful command differences vs reset occur at the first shot on most starts. Numerical differences below 3e−14 in nominally idle commands can cause earlier bitwise divergence. The audit records both exact differences and those above 1e−6. Gain errors for carry averaged .134 on moving non-recovery ticks and .212 during moving recovery. Reset averaged .144 and .178. These estimates include stationary commands used for correcting drift when a nonzero write was actually sent.

All 54 legal arm returns drew replies. For reset, 16 of 21 replies changed multiple dimensions, including seven consecutive changes by the inherited rule. This sample does not establish coverage or opponent reliability. Policy p99 was 3.08 ms with zero deadline overruns for carry and 2.83 ms with one for reset. The simulated camera and control loop exceeded 16.67 ms on 400 of 2,260 and 812 of 3,191 ticks respectively.

The drive_assessment review independently flagged the terminal-to-opening mismatch and proposed paired histories with a common intervening setting. See [CL621](../cl621_joint_recall/README.md). Primary implemented and verified the simulations. Use CL510 settings and run `python -m scripts.continual.native_batch drive_rally 0 1 2 3`, repeat with slots 4 through 7, then run `python -m scripts.continual.drive_rally_score`. The independent native witness verified applied commands, joint traces, events, placements and legal counts. Recorded CPU time 489.47 s.
