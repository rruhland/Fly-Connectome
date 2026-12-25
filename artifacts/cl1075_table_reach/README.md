# CL1075 · Practice on the same arm helped execute scaled table movements

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/table_reach.cjs) · [Evaluation](../../scripts/continual/table_reach.py) · [Results](results.json) · [Tests](../../tests/test_table_reach.py)

Use the commands from each of the four [CL1072](../cl1072_unbroken_response/README.md) continuous sessions up through drop eight. Check all sensor readings by replaying them, then repeat the writes with shoulder and elbow responses exchanged. Keep the disturbance direction. Test each acquired response independently from rest on 12 scaled movements decoded at the opening cues of [CL1066](../cl1066_response_persistence/README.md). Interpolate the known movement ahead by the estimated mean delay and divide by the estimated gain before applying the original rate and position limits. Only shoulder, elbow and wrist pitch are exercised. Each target has 23 samples at 30 Hz followed by eight holds.

| Response memory | First six | All | Holds | Turns |
|---|---:|---:|---:|---:|
| Same arm after bouncing | .0830 | .0688 | .0449 | .2080 |
| Same arm then freeze | .0831 | .0689 | .0449 | .2103 |
| Preparation only | .1078 | .0945 | .0694 | .1887 |
| Other arm after identical commands | .0870 | .1362 | .1469 | .2042 |
| Generic start after bouncing | .0781 | .0727 | .0620 | .1942 |
| Table prior only | .1029 | .0989 | .0853 | .1438 |
| Table prior frozen | .1188 | .1276 | .1066 | .2277 |
| No compensation | .2061 | .1982 | .1105 | .3340 |

Mean absolute joint errors in degrees. Turns score the first desired increment opposite to the last nonzero increment on that axis. Eleven targets contained turns. Measured path with same-arm memory averaged 4.46° and jerk per speed 501 per second squared.

The gain in overall accuracy survived both actuator orders and removing the strongest target against preparation, opposite arm and table alone. Averaged across histories, it won on 12 of 12 targets over preparation and table and 11 of 12 over the opposite arm. The difference over generic changed sign by actuator order. Continued updates during the probe failed the omission test against frozen memory. This supports learning the arm during practice. The contribution of table initialization remains uncertain. The increased error at turns motivated [CL1076](../cl1076_inverse_response/README.md). The player had the entire initial reference at the cue. No ball was present. Rally retention remains untested here.

Run `python -m scripts.continual.table_reach`. Python and Node CPU 8.76 s.
