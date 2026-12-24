# CL825 · A range of paddle angles changed every activation and saved one pair

[Protocol](PROTOCOL.md) · [Direct motor readout](../../scripts/continual/target_region.cjs) · [Generation](../../scripts/continual/target_region.py) · [Replay](../../scripts/continual/target_region_score.py) · [Results](results.json) · [Tests](../../tests/test_target_region.py)

**Stop at the primary screen.** Two separate gains over [CL818](../cl818_departure_clock/README.md), a pair on 81427 and a run through fourth on 81416. Neither type of gain survived removing its best release. No paired or through-fourth wins displaced. No additional comparisons or tuning.

Starting at the first provisional cue after the opening, use CL748's visible estimate of position along the shaft and its rate. During a provisional cue with a descending last mark, use the estimated post-impulse rate from CL731 if available. For each request project the shaft position through the approach and another .36 s of flight. A 3.54 m/s velocity jump times pitch in radians approximates the velocity change along the shaft. Compute the two signed pitch endpoints that would bring this projected position to ±56 mm after the flight. Clip each to ±4°. Ignore lateral error and future face movement in this approximation. Keep the old point aim when the estimate is unavailable.

Use the existing four table-motion responses to predict the pitch implied by conditioning on speed alone. Clip that pitch to the interval, then issue the original CL761 conditional first increment with the revised pitch demand. The achieved pitch can differ due to regularization, movement underway and command limits. The speed-only prediction fell at or below the lower endpoint on 249/339 applicable reads and at or above the upper one on seven. A generic bias may account for the small difference. The method assumes a region by design. It provides no evidence of learning the region from table tennis.

| 24 supervised follow-up drops | Active second | Pair / through fourth | Active / in band | End near Ready | Measured jerk per speed s⁻² | Reversals / moving s | Post-expiry travel ° |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL814 return only | 19 | 12 / 5 | 40 / 2 | 8 | 676 | 15.56 | 1.31 |
| CL818 departure | 22 | 12 / 3 | 40 / 6 | 9 | 672 | 15.33 | 1.42 |
| Angle region | 22 | 13 / 4 | 43 / 7 | 7 | 667 | 15.88 | 1.31 |

All 23 activations changed a command. All first and second contacts matched the departure arm before correction. Same miss on 81422, no premature or held activation, ten edge endings vs eleven, two open flights vs one at two seconds. Speed was 15.59°/s vs 15.22°/s. This panel inherited the starting pose, table-driven auxiliary training, supervision, visual learning and same-rig history of CL814 and CL818. These are simulation results only.

Initial generation and verification used 95.38 Python CPU seconds excluding Node. Use CL818 records and environment.

```sh
python -m scripts.continual.target_region
python -m scripts.continual.target_region_score
python -m pytest -q tests/test_target_region.py
```
