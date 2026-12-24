# CL790 · Freezing after two drops tied continued learning through fourth

[Protocol](PROTOCOL.md) · [Interventions](../../scripts/continual/ball_controls.cjs) · [Simulation](../../scripts/continual/ball_controls.py) · [Verification](../../scripts/continual/ball_controls_score.py) · [Results](results.json)

**No advantage over the simpler controls.** Reuse the two [CL789](../cl789_repeated_ball/README.md) arms and add four matched controls on all 36 offers. Freeze the saved discrepancy after the second drop of each history, invert it only at retrieval, adjust only time, or adjust only rise and effort. The last change can also affect the directional calculation. All retain the same within-drop learning. The verifier independently reconstructs the first public lesson, effective change, actuator and optical receipts, and saved state. Every first drop matched and frozen matched carry on the second drop.

| Memory use | Repeat timing, ms | Repeat 2+3 / 2–4 | Repeat active / in band | Change 2+3 / 2–4 | All 2+3 / 2–4 | All active / no active offers | End near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| Reset | 27.8 | 15 / 8 | 65 / 26 | 5 / 3 | 23 / 13 | 97 / 6 | 4 |
| Carry | 7.0 | 15 / 11 | 67 / 27 | 3 / 3 | 21 / 16 | 94 / 5 | 7 |
| Frozen | 12.2 | 15 / 11 | 66 / 30 | 4 / 3 | 22 / 16 | 96 / 4 | 7 |
| Reversed | 54.9 | 14 / 10 | 65 / 30 | 5 / 3 | 22 / 15 | 97 / 6 | 8 |
| Time only | 6.7 | 16 / 12 | 72 / 32 | 3 / 2 | 22 / 16 | 99 / 4 | 6 |
| Rise and effort | 27.8 | 16 / 12 | 66 / 29 | 5 / 3 | 24 / 17 | 98 / 7 | 4 |

On the 24 repeats carry gained and displaced one through fourth vs frozen. Against reversed it gained four and displaced three, giving zero after trimming the best release. Across the 12 offers on the middle law, carry's median absolute error dropped to 7.5 ms vs frozen's 50.3, while active pairs went from five to six and sequences through fourth from five to six. Reset already got nine pairs. The time-only change also lost two pairs on the eight surprise exposures. Keep both partial changes as comparisons.

All six groups had zero missed activations. Across all offers measured reversals per moving second ranged from 15.47 to 16.08, jerk per speed from 641 to 703 s⁻² and median travel after expiry from 1.24° to 1.74°. The same two-second simulated conditions and limitations as CL789 apply. First contact passive. Timing is median absolute error relative to each arm's own second contact. No independent release set here. See [CL791](../cl791_ball_replication/README.md). Generation and final scoring about 518.74 Python CPU seconds excluding Node. The effort check uses the actor's original learned gravity estimate.

```sh
python -m scripts.continual.ball_controls
python -m scripts.continual.ball_controls_score
python -m pytest -q tests/test_ball_controls.py
```
