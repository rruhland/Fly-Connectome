# CL235 · Identify a drive change during a stroke

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/drive_practice.py) · [Observer](../../scripts/continual/drive_observer.py) · [Scorer](../../scripts/continual/drive_observer_score.py) · [Results](results.json)

Practice a borrowed stroke on each of 103 earlier inputs, separately with normal and weak torque. Fit two CL203 movement models to 2,163 encoder changes each. No delay during practice. During each of the 62 [CL234](../cl234_drive_switch/README.md) arrivals under four conditions, compare five observed encoder changes against both models using both immediate and delayed command histories. The initial sample is public. Use the first movement for initial velocity and predict readings two through five. All encoder readings are rounded to 4,096 counts per revolution. Choose the smallest accumulated squared error. Start the correction after command six using the prespecified one-sample lead for weak, three for combined, zero otherwise. Only the first six commands and corresponding measurements are shared across alternatives.

| Controller | Normal | Weak | Delayed | Combined | Legal / stable over 248 |
|---|---:|---:|---:|---:|---:|
| Unchanged | 34 | 15 | 33 | 7 | 89 / 59 |
| Always lead one | 29 | 22 | 39 | 9 | 99 / 65 |
| Always lead two | 24 | 22 | 35 | 13 | 94 / 67 |
| Always lead three | 21 | 17 | 32 | 16 | 86 / 62 |
| Simple capped follower | 29 | 22 | 33 | 15 | 99 / 70 |
| One practice input per body | 31 | 17 | 33 | 11 | 92 / 60 |
| Eight | 34 | 22 | 34 | 16 | 106 / 69 |
| All 103 | 34 | 22 | 33 | 16 | 105 / 68 |

The learner identified 246 of 248 conditions. One nominal looked delayed and one combined looked weak. Relative to unchanged it saved four and three weak returns on A and B, five and four combined, with no losses. Removing the best launch leaves net gains of two and one weak and three and three combined. First five nominal, weak, delay and combined counts were 3/1/3/1 on A and 3/3/4/3 on B. Training on only the 68 nominal successes or 35 nominal faults gave the same counts as the full model. A simple comparator won two more stability checks overall. Eight inputs sufficed for the observed nominal gains.

The practice grouping, queue hypotheses and correction sizes were supplied. The learned quantity is the movement law, with test-time identification from the current stroke. No advantage for remembering past tests was shown. All comparisons are fixed historical exposures with paired simulation outcomes. [Next test](../cl236_drive_transfer/PROTOCOL.md).

Run python -m scripts.continual.drive_practice and python -m scripts.continual.drive_observer_score in the CL161 environment. 206 new branches and about 57 worker CPU seconds.
