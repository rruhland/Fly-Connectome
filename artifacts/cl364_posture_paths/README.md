# CL364 · Static posture fits overstate low shot access

[Plan](PROTOCOL.md) · [Analysis](../../scripts/continual/posture_paths.py) · [Per-path evidence](results.json.gz) · [Tests](../../tests/test_posture_paths.py)

The best free CL354 fits put a paddle on every low shot in the optical model. Sample the native stand, table, arm and camera geometry at the endpoint, through the drive and along the approach. Time even a successful path from the actual incoming cue. The last column allows simultaneous reference changes on all joints at .8 of stride and just two ticks of lag. It omits further motor constraints.

| Inputs | Fit | Fitted / attempted | Clear path among fits | Clear and within time |
|---|---|---:|---:|---:|
| Altered openings | Free | 12/12 | 2 | 0 |
| Altered openings | From cue | 3/12 | 3 | 3 |
| Earned shots | Free | 28/28 | 23 | 9 |
| Earned shots | From cue | 23/28 | 23 | 23 |
| Stable subset of earned | From cue | 19/20 | 19 | 19 |
| CL349 low, positive shoulder | Free | 7/7 | 1 | 0 |
| CL349 low, negative shoulder | Free | 12/12 | 9 | 0 |
| CL349 low, either side | From cue | 6/19 | 6 | 6 |

Six of seven positive-shoulder low endpoints intersected the arm base or shoulder with the elbow by 25–48 mm. All ten positive-shoulder altered openings failed clearance too. Stop that posture family. For negative-shoulder low fits the median time available was 20.37 ticks versus 47.27 for optimistic travel. Among all 19 low shots the six timely fits from the actual start include every one of the four recorded wins, leaving two candidates for additional returns. This is a screen on specific fitted movements. It does not prove any shot impossible. The nine clear negative-shoulder free paths are tested with much earlier onset in [CL365](../cl365_recovery_teacher/README.md).

Reproduce with `python -m scripts.continual.posture_paths` in the CL161 environment. 17.78 CPU seconds. Static diagnosis only.
