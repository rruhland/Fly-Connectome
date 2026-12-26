# CL1159 · Remembering the average drop hurt when direction reversed

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/drop_switch.py) · [Audit](../../scripts/continual/drop_switch_score.py) · [Results](results.json) · [Tests](../../tests/test_drop_switch.py)

Four new simulated installations, each with a flexible racket and changing ball, camera and grip. The first three drops drift one way, the next three drift the other way, and the last two return to the first direction. The fourth and seventh drops change only release bias in addition to ordinary sampling variation. Each setup ends with a held descent. The motor gets public observations and no change labels. Reused [CL1157](../cl1157_pose_budget/README.md) with an added comparison freezing motor response after setup. Every issued movement, preparation and visible lesson was checked during replay.

| 32 releases | Powered second | Pairs | Through fourth | Powered hits | Best | Edge exits | Open at 2 s | Preparation flags / 36 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Narrow, 11 counts | 25 | 6 | 3 | 39 | 6 | 18 | 3 | 9 |
| Wide, 18 counts | 29 | 5 | 3 | 42 | 4 | 14 | 3 | 10 |
| Wide with mean release memory | 25 | 5 | 2 | 35 | 4 | 19 | 1 | 7 |
| Same memory, motor frozen after setup | 27 | 5 | 2 | 36 | 4 | 21 | 0 | 11 |

All started on 32 of 32 drops and made a powered second on three of four first drops. Median one. All held trials remained inactive. The first impact is passive. Powered hits require paddle speed above 50 mm/s and at least 45 mm of rise. Each simulation carries the arm state and memories through the nine offers. This is a development panel.

## What broke

On drops two and three, memory reduced mean absolute outgoing lateral speed from 84 to 59 mm/s and earned 12 vs 11 powered hits. On the first reversal it increased that speed from 62 to 123 mm/s and earned two vs seven hits. On the next two it earned five vs seven. On the switch back both earned six, then memory earned six vs seven on the last drop. It lost three, one, two and one hits across installations. The incoming optical estimate changed sign on the first reversed fall on all four setups, but the running mean still pointed in the original direction going into all three reversed drops. [CL1161](../cl1161_release_direction/README.md) tests remembering how often the direction repeats.

Wide preserved all narrow powered seconds but lost the pair on 115906. Adding memory to wide lost seconds 115904, 115906, 115913 and 115933 and the pair on 115922. Continuing motor learning with mean memory applied 1,714 later updates across the four histories vs zero after setup for startup. It lost a net hit. No general continual advantage.

## Movement

Matched rapid turns for wide and narrow were 2.14/s with jerk per speed 649 and 661 respectively. Comparing mean memory with wide gave 2.21 vs 2.43/s and 681 vs 667. Maximum 100 ms preparation travel was 3.21, 3.62, 2.73 and 2.73 mm in table order. For wide the shoulder, elbow and wrist ranged from −3 to +4, −3 to +2 and −2 to +2 encoder counts of signed departure in overlapping 100 ms windows. All final windows passed the simulated travel and peak speed tests. Earlier windows still flagged movement, including two new preparations on wide vs narrow. These simulated motions cannot establish physical readiness.

Run `python -m scripts.continual.native_batch drop_switch 0 1 2 3` then `python -m scripts.continual.drop_switch_score`. Generation 628.51 and verification 185.56 Python CPU seconds.
