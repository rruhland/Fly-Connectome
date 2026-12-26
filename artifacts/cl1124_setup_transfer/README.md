# CL1124 · Quieter before the first release, no extra first hits

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/setup_transfer.py) · [Replay](../../scripts/continual/setup_transfer_score.py) · [Results](results.json) · [Tests](../../tests/test_setup_transfer.py)

Four unfamiliar simulated desks, each with a different two-mode flexible paddle, grip, wrist placement and delay. The new combinations use the [CL1096](../cl1096_drifting_desk/README.md) generator with the same shifted release. Cross original and [centered](../cl1122_centered_setup/README.md) empty calibration with a fixed .8 rebound estimate and a running mean of first optical rebound measurements. The joint and visual estimators continue updating in all four conditions. Identical first traces within each calibration across the two rebound conditions. No privileged inputs.

| Calibration and rebound | First active second / 4 | Later / 28 | Pairs / 32 | Through fourth / 32 | All active | Best run | Flagged preparations / 36 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original fixed | 2 | 17 | 11 | 4 | 38 | 4 | 8 |
| Original updating | 2 | 16 | 11 | 4 | 37 | 5 | 7 |
| Centered fixed | 2 | 14 | 9 | 2 | 30 | 5 | 3 |
| Centered updating | 2 | 16 | 10 | 4 | 35 | 5 | 4 |

The initial landing is passive. Score the following active strikes within two seconds. No runs reached eight. Two or three trials per condition still had an open physical trajectory at the horizon. Each condition missed the same ten starts and stayed inactive on all four held descents. See [CL1125](../cl1125_departure_clock/README.md). The first two setups with higher rebound (.75 and .79, indices 1 and 2) accounted for every pair. They also differed in camera placement, grip and dynamics, so this cannot isolate rebound.

**The learning effect changed with calibration.** Updating gained five active hits without losses under centered calibration, spread across three installations. Under original calibration it lost one net hit, including the second strike on 112407. The original updating player previously gained seven on CL1096. A favorable control comparison alone would miss that the centered updating player still trails the original updating player. Keep original as the comparison.

## Movement and timing

For updating players the worst travel in any 100 ms window over the half second before the first drop changed from 2.36, 1.36, 3.91 and .49 mm to .15, .49, .23 and .53 mm. All three initial flags cleared. Later flags appeared on 112406 and 112420. The threshold is over 1 mm travel or 50 mm/s peak speed in any of 13 windows. Measured startup jerk per speed rose from 634 to 780 and rapid turns from .20 to .30/s. During matched play the figures changed from 692 to 697 and 2.89 to 2.57/s. Mean absolute external and wrist camera age errors rose from 3.0 and 4.25 ms to 9.0 and 8.0 ms. Mean first grip error stayed near 1.2°. A quiet simulated paddle at release gives no assurance of smooth startup or safe use.

Run `python -m scripts.continual.native_batch setup_transfer 0 1 2 3` then `python -m scripts.continual.setup_transfer_score`. Generation used 787.54 Python CPU seconds and replay used 177.25.
