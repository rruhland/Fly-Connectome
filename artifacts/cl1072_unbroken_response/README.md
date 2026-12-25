# CL1072 · Better joint prediction gave one extra pair in play

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/unbroken_response.cjs) · [Sessions](../../scripts/continual/unbroken_response.py) · [Replay](../../scripts/continual/unbroken_response_score.py) · [Results](results.json)

In [CL1071](../cl1071_position_response/README.md) we kept the response learner running through calibration, preparation, active play and idle movements. Here the same learned response drove the next action. Each of four new simulated sessions started with 110 empty calibration steps and ran eight supervised drops plus a held descent. Camera timing, grip, wrist view, external view, ball response and paddle dynamics varied. Each player saw its own resulting observations. All four continued to learn visual and flight corrections. The generic control replaces only the initial joint response prior. It retains the rest of the trained player.

| Joint response | First pairs / 4 | Later pairs / 28 | Later through fourth | Later active hits | Later missed starts | Preparation flags |
|---|---:|---:|---:|---:|---:|---:|
| Continuous from table | 2 | 5 | 0 | 31 | 8 | 1 |
| Reset to table each drop | 2 | 4 | 1 | 28 | 8 | 1 |
| Freeze after initial preparation | 2 | 5 | 1 | 27 | 8 | 4 |
| Continuous from generic | 2 | 3 | 2 | 31 | 8 | 2 |

A pair means active strikes on contacts two and three after passive contact one. Two seconds can censor longer runs. All four had a median longest run of one across all 32 offers. Continuous memory added seed 107220 over the per-drop learner without losing a prior pair. Removing that setup erased the gain. Compared with generic it also gained 107234 but gave up two later runs through fourth. All seven continuous pairs were in the fast and rigid sessions. [CL1074](../cl1074_paddle_crossing/README.md) separates this from the different camera and release histories.

Over 24.8 s of matched later play, measured jerk divided by speed fell from 732 to 698 per second squared versus reset. Rapid turns rose from 3.19 to 3.55 per second, exceeding the 10% allowance. No player wrote early or activated on a held descent. Preparation flags include held offers. Retain as a comparison only. The Ready posture, supervised release, movement goal and existing camera pipeline remain. This cannot verify unassisted real release or hardware safety.

Replay checked observations through the first differing action, reproduced camera corrections, commands and measurements and independently solved the joint regression from previous observations. Run in a scratch checkout with the same dependencies as [CL1052](../cl1052_blade_sessions/README.md). Run `python -m scripts.continual.native_batch unbroken_response 0 1 2 3` then `python -m scripts.continual.unbroken_response_score`. Python CPU 652.36 s generation and 158.90 s verification, excluding Node. [Tests](../../tests/test_unbroken_response.py).
