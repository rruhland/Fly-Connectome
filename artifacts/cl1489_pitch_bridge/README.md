# CL1489 · Using the same signed angle reflected the racket

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/pitch_bridge.py) · [Audit](../../scripts/continual/pitch_bridge_audit.py) · [Scorer](../../scripts/continual/pitch_bridge_score.py) · [Results](results.json) · [Tests](../../tests/test_pitch_bridge_audit.py)

**Independent review caught an axis mismatch.** Positive CL373 pitch faces toward the handle along local +z. The desk handle is painted along local −y and positive pitch faces +y toward the tip. Both the installed pitch and the transferred estimate in this test used identical numbers in the two coordinate systems. This evaluates a reflected installation. Use [CL1490](../cl1490_same_handle/README.md) for physically consistent angles. Retain this failure as a sensitivity result.

## Shared design for CL1489–91

Use [CL1442](../cl1442_renew_motion/README.md) with prior bounce practice on four livelier simulated setups. Use offers zero and one per setup in order, including failures. Keep 30 Hz wrist and external cameras, actuator effects, safety checks, direct pitch control and updates unchanged. Reset the body across tasks. The only new information is the initial pitch estimate from [CL1488](../cl1488_ready_normal/README.md) replacing the wrist estimate. The evaluator sets the mount and renders its effects. The arm never receives the true angle. First drops measure setup transfer. The second includes continued camera and motor learning on a different release. It cannot isolate the value of learning without a frozen comparison.

Count consecutive contacts after the opening with paddle speed upward above 50 mm/s and at least 45 mm rise. Every release activated. Pairs give hits on each drop in setup order.

| Estimate | Initial mean absolute error | Four pairs | First + second | Total |
|---|---:|---|---:|---:|
| Wrist | 1.643° | 1/0, 2/0, 1/3, 1/2 | 5 + 5 | 10 |
| Table median | .202° | 1/0, 1/0, 1/1, 2/0 | 5 + 1 | 6 |
| Median sign × 3° | 1.063° | 1/1, 2/0, 1/3, 1/0 | 5 + 4 | 9 |
| First table attempt | 1.095° | 1/0, 1/0, 1/2, 2/2 | 5 + 4 | 9 |

One gained hit and five displaced against wrist. Totals unchanged at 35, 40, 50 and 55 mm. Over 6.033 common seconds measured reversals were 88 table vs 86 wrist with mean jerk per speed 559 each. Reject promotion. This test concerns calibration of an already practiced skill in simulation.

The audit checks 291 actuator receipts per pair across preparation and both releases, motion limits, updates, consecutive hits and shared exposure. It relies on stored detections and the starting estimate. No independent rendering or bounce physics replay. In a disposable checkout with existing dependencies and this study's generated JSON and trajectories absent, run the following. Use one numerical thread per job. CPU 206.52 s. Run the [metadata publisher](../../scripts/continual/portable_trial_pins.py) once at the end of the series to verify inputs and give source paths relative to the checkout.

```sh
python -m scripts.continual.native_batch pitch_bridge 0 1 2 3
python -m scripts.continual.pitch_bridge_score 1489
```
