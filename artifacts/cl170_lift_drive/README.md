# CL170 · More lift on every hit, no extra wins on separate shots

[Protocol](PROTOCOL.md) · [Movement](../../scripts/continual/lift_drive.py) · [Trials](../../scripts/continual/drive_trials.py) · [Grader](../../scripts/continual/lift_drive_score.py) · [Results](results.json)

Starting with the CL161 wide sweep, roll .10 rad toward center. On the 51 above-blade stock misses this kept all 28 existing sweep contacts and raised the outgoing vertical velocity on every one. But gains occurred only in practice. The faster commanded pan rate made little difference to forward exit velocity. None of the interventions passed the preregistered test.

| Original high misses | Practice (35) | Separate (16) |
|---|---:|---:|
| Contacts, each action | 17 | 11 |
| Baseline legal / stable | 5 / 2 | 1 / 1 |
| Lift legal / stable | 8 / 6 | 1 / 1 |
| Drive legal / stable | 5 / 2 | 1 / 1 |
| Both legal / stable | 8 / 6 | 1 / 1 |
| Median lift change in vertical speed | +.262 m/s | +.239 m/s |
| Median drive change in forward speed | +.011 m/s | 0 m/s |

Lift also increased inward speed by .542 and .502 m/s at the median, a descriptive check using the side of the actual exit. It did little for forward speed, which fell by .049 and .012 m/s. Drive alone changed commands but left five forward velocities exactly unchanged in each set. On practice it traded two legal wins for two others. The combined action achieved median forward speed changes of .051 and −.005 m/s.

Across all 155 earned shots, adding these alternatives to the previous nine movement combinations and the original pan raised hindsight stable coverage from 62 to 66 of 103 in practice and left 37 of 52 on the separate archive. Stability requires legality at nominal and both ±1 mm perturbations. Replaying the original stock, pan and mixed policy reproduced commands, encounters, exit and scoring. Native trials used 107.94 worker CPU seconds. Stop standalone lift and rate changes. Investigate how to deliver forward speed at the point of contact, checking the physical effect of an action before training a selector.

Run python -m scripts.continual.lift_drive_score in the project environment with PYTHONPATH=.:src. Run the lift_drive module to generate missing native batches with the same environment as CL161.
