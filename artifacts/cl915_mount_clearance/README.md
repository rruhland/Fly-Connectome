# CL915 · Three waiting postures failed the low-ball clearance test

[Protocol](PROTOCOL.md) · [Offline fit](../../scripts/continual/mount_clearance.py) · [Results](results.json) · [Tests](../../tests/test_stroke_replication.py)

Seven of 24 [CL909 carry](../cl909_intercept_games/README.md) endings involved the ball hitting the wrist camera foot. Five had no paddle contact and two had contact. These are ball collisions with the fixture. The diagnostic does not measure arm collisions or establish a mechanical limit.

Use each of those seven forecasts and its immediately preceding legal return. Test the recorded reference, the mixed CL604 waiting pose and the low CL604 pose. Grant perfect preparation, both lateral directions and either face. The early fit also grants the later forecast 3–12 cycles sooner. The offline teacher has access to the fixture event and kinematic model. It looks for contact after the bounce, at y ≤ −1.369 m, at least 50 mm forward of the failure position on fixture cases. Screen the geometry, rates, departure and disk clearance at the fitted encounter. No new simulator games or controller updates.

| Waiting posture | Fixture cases passing / 7 | Prior successes passing / 7 | Median fitted offset on fixture cases |
|---|---:|---:|---:|
| Usual | 0 | 6 | 130 mm |
| Usual, early | 0 | 7 | 127 mm |
| Mixed | 0 | 5 | 227 mm |
| Mixed, early | 0 | 6 | 201 mm |
| Low | 0 | 0 | 166 mm |
| Low, early | 0 | 3 | 129 mm |

The screen requires an offset at most 55 mm alongside the other conditions. Offsets describe the selected joint solution with all costs included. No posture reached four failures and six controls, so the larger screen was skipped. A finite fit, a conservative 50 mm margin, approximate flight and a shared stroke family cannot rule out other legal solutions. The poor control coverage of the low pose argues against using it as a universal waiting position. The controls needed no fixture margin.

Reproduce in the CL907 environment with `python -m scripts.continual.mount_clearance`. Recorded CPU 5.51 seconds.
