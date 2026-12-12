# Can the arm learn a new left stroke from repeated misses?

**Keep the incumbent.** The learned movement earned four legal returns on the seven training launches. It saved no further shot on the four reserved approaches or 44 earlier rapid arrivals. All were historical responses. The 11 TT1301 launches are distinct and disjoint from the earlier panel. That panel contains repeated starts across opponents.

| Approaches | Prior | Learned | Before practice | Fixed cue | Rotated cues | Without protection |
|---|---:|---:|---:|---:|---:|---:|
| First seven TT1301 | 0 | 4 | 1 | 1 | 0 | 4 |
| Remaining four TT1301 | 0 | 0 | 0 | 0 | 0 | 0 |
| TT1280, 44 arrivals | 24 | 24 | 24 | 24 | 24 | 20 |

At control six, the player uses the camera estimate of when and where the incoming ball will cross y = −1.53 m. It aligns the earlier unsuccessful drives to this time and learns how to change a shared stroke with projected position and timing. The five active joints receive 12 controls with live encoder feedback, then hold. Only the training evaluator observes departure speed and scores perturbations. Nineteen rounds of practice change a single matrix for all seven launches. No search or simulator runs in the player.

The protected rule changed seven training shots, three of four reserved shots and 11 of 44 earlier arrivals. It requires an estimated upward speed of at least .20 m/s at the crossing. We chose the range after inspecting historical camera cues and outcomes. The rule excluded all prior wins. Removing the upward speed requirement spoiled four. This result cannot establish preservation on new wins.

[TT1331](../tt1331_native_motion/summary.json) regenerated the public camera and arm history through the decision and reissued all 25 altered command sequences in native physics, including the four stress tests. The reissued sequences contained 1,017 controls including holds. Awards and separation measurements matched. In [TT1332](../tt1332_left_stability/README.md), only one of the four training wins survived six or more of eight small motor perturbations. These are isolated strokes with no credit for continuation or online adaptation.

[Plan](protocol.json) · [Readout](motion.json) · [Scores](summary.json) · [Training](../../scripts/experimental/tt1330_left_motion.py) · [Native replay](../../scripts/experimental/tt1331_native_motion.py) · [Tests](../../tests/test_tt1330_left_motion.py)
