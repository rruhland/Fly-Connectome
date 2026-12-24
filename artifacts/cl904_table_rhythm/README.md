# CL904 · Transferring table timing reduced jerk but lost six active hits

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/table_rhythm.cjs) · [Trials](../../scripts/continual/table_rhythm.py) · [Scoring](../../scripts/continual/table_rhythm_score.py) · [Results](results.json) · [Tests](../../tests/test_table_rhythm.py)

**Keep the original control.** The two timing models tied on every drop's number of active contacts. Both shortened four runs and improved none. The learned timing lost all three strikes near 16 cm. The drop in jerk came with less effective movement.

## Which knowledge transferred?

Recover [CL886](../cl886_motion_prior/README.md)'s lag correlations from the applied increments of three pitch joints in 24 table games. Average the three same-joint correlations at each lag. The adjacent correlation is .760, falling to .101 at lag five and becoming negative by lag eight. The short comparison keeps only the adjacent value and raises it to each lag power. Both models condition on the last accepted increment and the same pitch and speed requests as [CL902](../cl902_ready_response/README.md) cold online learning. Return only the next joint change. All roles continue fitting the body from commands and encoders during play. The optical calibration, simulated release checks and actuator history stay fixed.

| Timing | Active second / pair / through fourth | Active / in band | Reversals per moving s | Jerk / speed | Edge / settled / open |
|---|---:|---:|---:|---:|---:|
| Original | 7 / 5 / 4 | 23 / 3 | 15.17 | 752 | 3 / 6 / 3 |
| Table | 7 / 4 / 3 | 17 / 0 | 14.83 | 684 | 4 / 6 / 2 |
| Short | 7 / 4 / 3 | 17 / 0 | 14.67 | 642 | 4 / 6 / 2 |

Each role used the same 12 two-second releases and four held descents. Neither timing intervention started during a hold or added a miss. Both changed commands on all ten activated drops. On 90202 they lost contact four, on 90215 contact three. Each also lost two active strikes on 90203 and 90205. Active totals fell from ten to seven at the original actuator timing and from 13 to ten with an added interval of lag. These are development comparisons under simulated camera and body assumptions. No retention, real performance or post-expiry claim.

The replay checked calibration prefixes, response weights, optical observations, references and collisions. A separate dense covariance solve reproduced all 299 table and 293 short readouts. Recorded Python CPU 169.33 s excluding Node and the first run that failed during serialization.

```sh
python -m scripts.continual.native_batch table_rhythm 0 1 2 3
python -m scripts.continual.table_rhythm_score
```
