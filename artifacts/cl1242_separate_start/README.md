# CL1242 · Removing overlapping experience lost the gain in median run

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/separate_start.py) · [Independent checks](../../scripts/continual/separate_start_score.py) · [Results](results.json) · [Saved profile equivalence](../../tests/test_personal_start.py)

Use only attempts 51–55 and 57–58 for the personal arm model. These supply 161 pitch updates. The simulator uses 41–50 for the actuator fit and 56 for recurring oscillation. This changes both which recordings entered learning and how many. Same development setups as [CL1241](../cl1241_personal_start/README.md). Use the CL952 uncertainty in every case. In the rotated control give the shoulder the elbow response, elbow the wrist and wrist the shoulder. Update normally from there.

| Pitch response | Powered second / 32 | Through third | Through fourth | Total powered | Median run | Best |
|---|---:|---:|---:|---:|---:|---:|
| [Table reference](../cl1238_compact_transfer/README.md) | 29 | 14 | 1 | 46 | 1 | 3 |
| Seven recordings, updating | 26 | 15 | 2 | 45 | 1 | 4 |
| Seven recordings, freeze after setup | 24 | 13 | 1 | 44 | 1 | 3 |
| Rotated responses, updating | 29 | 16 | 4 | 53 | 1.5 | 4 |

**Do not switch the default.** Against the reference, learning with the seven-recording prior lost seconds on 123810, 123829 and 123834, including one first attempt. Gains in pairs were confined to one room, with a loss in another. Compared with freezing after setup, continued learning kept the previous seconds, pairs and triple and gained two seconds, two pairs and a triple. Pair gains survived excluding the best room against frozen only. Matched rapid turns were 2.66 vs 2.85/s and jerk per speed 667 vs 733/s². Full updates had one pair on first offers and five on the last two per room vs one and four for frozen and two and five for the reference. Each condition missed one activation, with no sustained preparation warnings or held starts.

The rotated control gained 0, 1, 0 and 6 total hits by room against the reference. The second and fourth rooms had exchanged shoulder and elbow actuator responses. That exchange differs from rotating all three. The rotated control displaced pair 123830. It powered fourths on 123815, 123833, 123834 and 123835 with pitch command travel averaging 36–45 counts per joint between hits. It had three pairs on first offers. There is no evidence here for deliberately misassigning a real arm's joint responses. Isolate the effect of the simulated actuator order from grip, timing and release differences before interpreting this result.

Run `python -m scripts.continual.native_batch separate_start 0 1 2 3` and `python -m scripts.continual.separate_start_score`. Generation 493.17 and verification 132.78 Python CPU seconds excluding Node.
