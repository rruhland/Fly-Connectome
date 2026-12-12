# Earlier rescues did not teach a reliable preparation boundary

A fresh Sol 6.2 review proposed learning where the paddle leaves a region associated with successful shots. Estimate position and orientation from public encoders using the earlier TT395 optical calibration. At cue +6 through +9, compare position, face direction and speed to the incoming camera projection. For each two-control phase, fit a linear boundary using differences between coached and original movements on the same approach. Scale by successful movement covariance. Flag excursions above the 97th percentile on earlier wins. Compare randomly reversed pair signs, differences of unpaired win and fault means, and projected horizontal distance from center.

Start with 349 earlier TT712 approaches and the 18 TT738 rescues. Test on ordinary TT775 movements, add the 712 ordinary examples and 13 TT778 rescues, then test on ordinary TT783. Training and evaluation have disjoint starts and cue readings at each stage. All games are historical.

| Warning | TT775 lateral AUC | Faults flagged / 11 | TT783 lateral AUC | Faults flagged / 11 |
|---|---:|---:|---:|---:|
| Paired repairs | .442 | 2 | .575 | 3 |
| Earlier pairs only | .442 | 2 | .564 | 3 |
| Random signs | .415 | 1 | .776 | 5 |
| Fault vs win | .577 | 2 | .602 | 0 |
| Projected width | .732 | 7 | .798 | 8 |

Stop before changing the movements. The simple width warning identified 15 of 22 lateral faults and flagged 60 successful returns. This justifies testing a more selective existing wide response with the new timing learner. It gives no evidence that moving a paddle across a learned boundary would help.

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt787_preparation.py). Run `python -m scripts.experimental.tt787_preparation run`.
