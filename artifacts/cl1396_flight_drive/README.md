# CL1396 · Another drive can produce powered triples at a motion cost

[Protocol](PROTOCOL.md) · [Practice](fit.json) · [Results](results.json)

Learned a new 44-weight pitch readout through population search in randomized practice. After the revised second crossing, center feedback on the CL1395 forecast. Original movement before the decision is exact. Compare with reusing the old motor at the new time. Keep the recorded lateral drive and expiry. These are counterfactuals with fixed prior experience. No new camera or arm history is learned under the intervention.

| 32 offers each | Original hits | Reuse | Learned | Powered triples, reuse / learned |
|---|---:|---:|---:|---:|
| CL1389 online | 29 | 33 | 32 | 4 / 3 |
| CL1389 frozen | 23 | 26 | 26 | 2 / 2 |
| CL1391 online | 25 | 25 | 25 | 0 / 0 |
| CL1391 frozen | 24 | 24 | 25 | 0 / 0 |

No displaced wins at 45 mm. Online mean third rise over all offers went from 18.54 to 20.62 mm and 20.33 to 20.95 mm with the new readout. Mean squared changes in pitch increments on active offers rose 29% and 31%. Terminal displacement also increased. Do not advance either drive. Test whether expected value can avoid unnecessary follow-through.

Run `python -m scripts.continual.flight_drive` then `python -m scripts.continual.flight_drive_score`. CPU 30.72 s.
