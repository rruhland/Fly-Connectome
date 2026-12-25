# CL1105 · Aligning the camera and arm clocks recovered useful lead

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/stamp_clock.py) · [Tests](../../tests/test_gap_bridge.py) · [Results](results.json)

Use the same CL1104 decision time across predictors. The player uses its latest estimate of the second contact, including a newer approach request when available. The gap forecast uses frozen table curvature with host camera stamps. Subtract the previously estimated external camera delay from the automatic empty-arm calibration. Compare with using another setup's estimate, an informed 50 ms and no correction. The physical contact time is used only for scoring.

| Mean absolute error in ms | Existing | Camera stamp | Startup delay | Other setup | Fixed 50 ms | Equal blend with existing |
|---|---:|---:|---:|---:|---:|---:|
| CL1094, 32/32 | 17.19 | 53.84 | 9.80 | 16.06 | 12.86 | 9.60 |
| CL1096, 26/32 | 25.84 | 52.94 | 11.24 | 14.76 | 11.58 | 12.48 |

All 58 startup-adjusted predictions were within one 30 Hz control tick of the actual second contact. There were 26 and 22 with at least 100 ms to spare. Six missed CL1096 starts had no prediction. The gains against existing survived removal of the strongest setup on both panels. On CL1096 the gains over the strong fixed and displaced estimates failed that check.

**Keep the gap forecast as a candidate.** The automatic estimate provided no robust incremental advantage over 50 ms on the more difficult setups. This is conditional accuracy on trajectories from the original player. Altering joint motion can also move the next contact. [CL1106](../cl1106_gap_play/README.md) tests actual movement. No real contact-time accuracy claim.

Run `python -m scripts.continual.stamp_clock` in the CL1104 environment.
