# CL1074 · Paddle dynamics changed later strikes on every setup

[Protocol](PROTOCOL.md) · [Sessions](../../scripts/continual/paddle_crossing.py) · [Verification](../../scripts/continual/paddle_crossing_score.py) · [Results](results.json) · [Tests](../../tests/test_unbroken_response.py)

Replay each of the four [CL1072](../cl1072_unbroken_response/README.md) continuous sessions with all four responses. Restart learning at the beginning of each session. Every original combination reproduced the same measurements, commands, detections, contacts and lessons. The other twelve combinations used the same release and camera schedules, allowing images and actions to change with the paddle. Each row contains the same eight missed starts and 24 starts. The columns A through D count pairs of active strikes on contacts two and three per eight offers.

| Paddle | A | B | C | D | Pairs / 32 | Through fourth | Active hits | Median run | Preparation flags on releases |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Slow | 0 | 0 | 0 | 0 | 0 | 0 | 21 | 1 | 2 |
| Mixed | 4 | 0 | 1 | 0 | 5 | 2 | 44 | 1 | 5 |
| Fast | 6 | 6 | 4 | 3 | 19 | 12 | 70 | 2 | 5 |
| Rigid | 6 | 6 | 4 | 3 | 19 | 11 | 65 | 2 | 0 |

Combined fast and rigid gained 33 pairs and 70 hits over slow and mixed. Removing the strongest setup still left 21 pairs and 43 hits of benefit. No response triggered early movement or permission on a held descent. This is a controlled comparison of four simulated histories. These are repeated releases across conditions.

| Contact medians | Speed 2 (mm/s) | Speed 3 (mm/s) | Rise 3 (mm) | Third contacts |
|---|---:|---:|---:|---:|
| Slow | 65 | −49 | 38 | 26 |
| Mixed | 153 | 3 | 62 | 24 |
| Fast | 221 | 170 | 116 | 25 |
| Rigid | 177 | 133 | 91 | 27 |

Medians include passive and missed-start contacts when present. First rise was about 111 mm for each response. The slow paddle met the ball on contact three in 26 drops but moved upward in only six of them. Test whether visible vibration during preparation and subsequent flight can teach the learner to compensate for motion after a command. The simulated assembly changes both camera shake and collision response. These results do not isolate those pathways or identify the actual hardware. The eight shared missed starts need a separate test.

Run `python -m scripts.continual.native_batch paddle_crossing 0 1 2 3` then `python -m scripts.continual.paddle_crossing_score` in a scratch checkout. Python CPU 646.57 s generation and 151.98 s verification, excluding Node.
