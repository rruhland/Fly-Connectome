# CL473 · Removing attraction to the starting posture

[Plan](PROTOCOL.md) · [Player](../../scripts/continual/free_posture.py) · [Verification](../../scripts/continual/free_posture_score.py) · [Evidence](results.json) · [Tests](../../tests/test_tool_coordinates.py)

Use the [CL460](../cl460_six_seconds/README.md) recordings for original controls. Independently play and reissue all four new variants. Start in the supplied neutral posture. Replace attraction to its joint angles with increments from the current command and recompute the tool projections and crossing plane from the latest public joint readings at each step. Static keeps the initial projections and plane without the attraction. All moving recipients except the assisted comparison use the designed reciprocal interaction and visible ballistic forecast. No new bounce practice. The cold condition resets only the inverse motor.

| Controller | Center | Changed | Peak °/s over 50 ms, center / changed |
|---|---:|---:|---|
| Free online | 10 | 4 | 27.1 / 13.4 |
| Free frozen | 5 | 4 | 24.1 / 31.5 |
| Free cold | 3 | 5 | 15.5 / 27.0 |
| Free static frame online | 2 | 2 | 23.8 / 26.7 |
| Original online | 8 | 3 | 14.7 / 13.9 |
| Original frozen | 8 | 3 | 23.0 / 13.9 |
| Original cold | 4 | 4 | 7.9 / 27.1 |
| Stationary | 3 | 3 | 0.9 / 1.3 |
| Assisted | 3 | 5 | 37.3 / 32.7 |

All scores are uninterrupted qualifying flights in six seconds, with both new online runs ending in a drop. Online versus original changed writes at ticks 10 and 12. Free online versus free frozen first differed at 60 and 50. The gain on center did not repeat on the changed setup. The changing frame mattered on both, but the cold result on changed fails the adoption criterion. Stop. The two cases are familiar and highly sensitive to quantized writes.

Use CL460 settings and run `python -m scripts.continual.native_batch free_posture 0 1` then `python -m scripts.continual.free_posture_score`. Primary, 109.74 worker CPU seconds. No hardware.
