# CL755 · A broader lift window did not beat a single earlier speed request

[Protocol](PROTOCOL.md) · [Joint readout](../../scripts/continual/lift_interval.cjs) · [Simulation](../../scripts/continual/lift_interval.py) · [Verification](../../scripts/continual/lift_interval_score.py) · [Results](results.json)

**Stop this intervention.** A broader velocity request added four second-third pairs vs [CL749](../cl749_shaft_control/README.md) center without displacing a pair. It gained two and lost one vs drift. Removing one release erased that advantage. The midpoint tied on pairs and kept three more runs active through fourth. It too gained only one pair vs drift. Both timing changes passed the relative movement check and failed the behavioral screen.

| Eight fresh drops on both blades | Second | Pairs rigid / flex | Through fourth | Zero active | Active hits | Within 140–180 mm | Open at 2 s | Terminal near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Center | 8 | 4 / 2 | 6 | 3 | 38 | 13 | 7 | 3 |
| Drift | 13 | 6 / 3 | 9 | 2 | 46 | 10 | 7 | 3 |
| Midpoint | 12 | 7 / 3 | 9 | 2 | 49 | 23 | 9 | 1 |
| Interval | 12 | 6 / 4 | 6 | 2 | 45 | 21 | 8 | 1 |

| Whole arm at 30 Hz | Full-step writes | Measured speed °/s | Reversals / moving s | Issued / measured jerk per speed s⁻² | Median travel after expiry ° |
|---|---:|---:|---:|---:|---:|
| Center | 338 | 15.11 | 16.5 | 1332 / 693 | 1.16 |
| Drift | 339 | 14.29 | 16.1 | 1310 / 658 | 1.12 |
| Midpoint | 354 | 15.45 | 16.2 | 1308 / 613 | 1.92 |
| Interval | 361 | 15.80 | 15.3 | 1238 / 570 | 1.79 |

The CL739 motor estimates how joint commands affect motion using public encoder readings. Hold the pitch request at the predicted time and divide the speed precision equally between that time and one command interval earlier. The comparison places all speed precision at the midpoint. Drop expired speed requests. Only a single current increment emerges from the regression. No new trajectory or controller-side simulator. All four share CL749 assumptions, within-offer adaptation and CL753 repeated settling with zero and both directions. The 33 ms width is supplied, informed by earlier experiments.

All arms activated with no unauthorized write. Median verification, initial write and first .17° measured movement occurred at 167, 233 and 333–350 ms. These are simulated times. There are no waiting controls. Recovery and long-run scores are incomplete at this horizon. No retained bounce memory, hardware or table qualification. [CL757](../cl757_flex_intervention/README.md) separates timing from the tool effect in the earlier failures.

Use the CL751 environment. About 215.44 Python CPU seconds excluding Node for new frames.

```sh
for k in 0 1 2 3
do
    python -m scripts.continual.lift_interval "$k"
done
python -m scripts.continual.lift_interval_score
python -m pytest -q tests/test_lift_interval.py
```

The result test also reads [CL756](../cl756_bounded_response/README.md).
