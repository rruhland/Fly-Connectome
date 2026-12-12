# Was there time to save the shots flagged at control six?

Only two of the eight TT1543 faults flagged by the [earlier warning](../tt1546_early_alert/README.md) had a legal option in 60 tested movements. The same warning risked four wins. Even choosing perfectly within the available movements leaves six warned faults unanswered.

| Original follow-ups | Faults | Cold / 20 | Seeded / 20 | Current motion / 20 | Any of 60 | Any on warned faults |
|---|---:|---:|---:|---:|---:|---:|
| TT1430 mixed | 36 | 12 | 6 | 2 | 14 | Not tested |
| TT1502 | 10 | 5 | 2 | 0 | 5 | 3/6 |
| TT1543 | 12 | 3 | 1 | 2 | 4 | 2/8 |

Each entry counts faults with at least one legal alternative in a fixed number of attempts. The arm used ordinary control for six ticks, then two rate-limited joint targets. The cold set used one nominal target pair and 19 Sobol Gaussian perturbations. Seeding used five [TT1550](../tt1550_departure/README.md) successes plus three perturbations of each. Those successes were learned for the start of the stroke. TT1507, which supplied the five seeds, is excluded. The third set offsets two targets relative to an extrapolation of the current joint reference. Earlier practice gave no advantage at this later decision time.

The training referee independently scored each action from an identical incoming ball. It checked original successes, failures and separation velocities. [TT1600](../tt1600_late_cuts/summary.json) supplied the 29 latest arrivals. No state snapshots, contacts or teacher measurements enter the direct action readout. The [timing comparison](../tt1608_first_motion/README.md) tests when preparation needs to start.

[Protocol](protocol.json) · [Results](summary.json) · [Training script](../../scripts/experimental/tt1601_warning_practice.py) · [Action set](programs.npz)
