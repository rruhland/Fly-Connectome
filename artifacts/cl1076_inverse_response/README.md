# CL1076 · The full response improved turns but increased command jerk

[Protocol](PROTOCOL.md) · [Filter](../../scripts/continual/inverse_response.py) · [Motor](../../scripts/continual/inverse_response.cjs) · [Results](results.json) · [Tests](../../tests/test_table_reach.py)

Use the same four simulated arm histories and 12 known movements as [CL1075](../cl1075_table_reach/README.md). Independently fit the response by batch regression on the preceding observations. The old temporal center readout reproduced every frozen probe score. The new readout applies a regularized inverse to the known reference, allowing the next seven desired samples, and bounds and quantizes each new write. All response estimates remain frozen during these probes. The `other` control exchanges the two proximal filters from the same fit.

| Readout | Mean error ° | Turn error ° | Measured jerk/speed | Issued jerk/speed |
|---|---:|---:|---:|---:|
| Temporal center | .0689 | .2103 | 501 | 458 |
| Full response | .0673 | .1548 | 511 | 583 |
| Preparation only | .1142 | .1882 | 551 | 580 |
| Table only | .1258 | .2119 | 546 | 612 |
| Generic then bouncing | .0719 | .1498 | 507 | 596 |
| Swapped filters | .1247 | .1670 | 510 | 590 |

Reject for promotion. Turn error fell by 26% against the frozen center but missed the .144° target from the updating table prior. Measured travel increased from 4.45° to 4.62° and reversals fell from 2.40 to 2.33. Measured jerk per speed stayed within the allowance while command jerk per speed rose 27%. Both ratios have units of inverse seconds squared. The generic initial response performed slightly better at turns. Preview of a known movement does not demonstrate control under mid-stroke revisions, a bouncing paddle or successful play.

Run `python -m scripts.continual.inverse_response`. Python and Node CPU 4.64 s.
