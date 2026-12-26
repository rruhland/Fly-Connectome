# CL1551 · Learn a range of acceptable drift from earlier attempts

[Protocol](PROTOCOL.md) · [Learner and active reissue](../../scripts/continual/flight_band.py) · [Audit](../../scripts/continual/flight_band_score.py) · [Results](results.json) · [Tests](../../tests/test_flight_band.py)

**A previously lost release powered a second contact on both exposure clocks.** It is the same release 154613 in two simulations. No previous score was displaced. The benefit came from a single setup. This qualified for a [fresh reversal challenge](../cl1555_flight_switch/README.md) only.

## Change the preparation from earlier optical outcomes

The player receives a new lateral lesson from the public side camera at the end of a drop. Permit lateral transport of 2.8 held ball radii during a 300 ms reference flight, leaving a nominal ball radius of clearance. The reference interval is fixed and the actual flight can be shorter or longer. The estimate uses displacement between observed lows, falling back to [partial optical motion](../cl965_arc_drift/README.md). It never gets the true impact, release direction or a simulation score.

If the measured rate exceeds the tolerated interval, project the current angular compensation onto the closest allowed value under the existing public linear response. Start from the applied pitch offset relative to the wrist estimate to account for quantization and clipping. Retain the last lesson on an in-band or missing observation. Clip to ±3° and apply through the ordinary two-stage preparation. This memory belongs to the session. The inherited wrist estimate, [CL1530](../cl1530_stopping_play/README.md) immediate body updates, pitch braking, direct joints, visibility, permission and expiry rules remain active.

## Repeat the known [CL1546](../cl1546_desk_span/README.md) varied launches

Each player encounters 16 launches from four installations under each exposure schedule. Count consecutive contacts beginning at the second, with upward speed above 50 mm/s and rise ≥45 mm before expiry. The zero player carries the same ordinary arm and optical learning with only this added compensation held at zero. The zero trajectories were read from the previous experiment.

| Exposure | Extra memory | Powered hits / pairs | Scored drops | Ordinary contacts | Measured rapid turns | Speed °/s | Jerk/speed s⁻² |
|---|---|---:|---:|---:|---:|---:|---:|
| Even | Zero | 9 / 4 | 5 | 52 | 8 | 18.89 | 493 |
| Even | Updating | 10 / 4 | 6 | 53 | 8 | 18.45 | 504 |
| Stamp-locked | Zero | 9 / 4 | 5 | 54 | 9 | 18.34 | 504 |
| Stamp-locked | Updating | 10 / 4 | 6 | 55 | 9 | 18.00 | 522 |

All first drops matched exactly. Five preparations per clock changed. Powered totals over the four attempts in order went from 2/3/2/2 to 2/3/2/3, with median zero and no triples. The recovered hit survived all tested thresholds from 35 to 55 mm. In 154610 the opening was lost over the edge. The following two weak drops did not earn hits. Together the three experiences moved the adjustment to +3°. The livelier restored drop 154613 returned at 60.5 and 59.6 mm from the center with rises of 78.6 and 79.8 mm.

Movement uses common active windows on all five joints. Step changes remained within active limits and total issued travel during preparation across the releases fell from 54.0° to 50.8° even and 49.5° to 45.0° locked. Measured jerk relative to speed increased on both clocks. The hold at expiry still interrupts active movement. The largest measured travel over the following four exchanges was 2.47°. The pilot cannot establish a smoothness improvement.

All 32 new releases activated, eight held controls inactive and zero scored hits after expiry. The audit checked 701 active decisions using delivered observations, 5,808 simulated actuator receipts and an independent projection of the public lesson. No physical trials. These are previously examined releases on a player with prior bounce practice.

Rebuild in a disposable checkout with generated files absent. Run `python -m scripts.continual.flight_band G` for G from 0 to 3, then `python -m scripts.continual.flight_band_score`. One numerical thread, 168.68 CPU seconds generation and 18.19 audit including children. Excludes tests and an initial startup error from a name collision with a parent method, corrected before generating any trajectories.
