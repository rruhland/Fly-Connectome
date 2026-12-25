# CL1091 · Shorter learned intervals helped one already successful drop

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/cycle_prior.cjs) · [Checks](../../scripts/continual/cycle_prior_score.py) · [Results](results.json)

Building on [CL1034](../cl1034_flight_covariance/README.md), this test carries the period across drops and omits conditioning on the last increment. The direct joint readout considers how changes at different times tend to vary together. Its covariance is 85% cosine of the lag at an estimated period and 15% independent variation. Phase and amplitude are free. The controller conditions on current pitch and speed requests and emits one bounded joint change. The adaptive variant estimates period from the first public rebound label in each earlier drop. Missing labels contribute nothing. The fixed version retains the period of the initial height request. Both use the same online body and ball learning as [CL1086 early](../cl1086_early_request/README.md).

| Prior | Active seconds | Pairs | Total hits | Longest |
|---|---:|---:|---:|---:|
| Learned period | 12 | 1 | 15 | 4 |
| Fixed period | 12 | 1 | 14 | 3 |
| Independent | 11 | 1 | 13 | 3 |

All 32 short releases. One hit each on four first drops. All missed the same six starts, with the same two preparation flags and no held starts. Both periodic players gained 108025, the one .53 opportunity found in CL1090. Only 108022 lasted longer with learned period. On matched later windows rapid turns fell to 2.67/s from fixed 3.49/s with jerk rising to 759 from 742. Against independent, turns were 2.75 vs 2.69/s and jerk 759 vs 757. The original CL1082 player still had two pairs and fewer rapid turns.

**No sustained improvement across drops.** No gain in pairs and the one additional hit compared with fixed disappears after omitting its setup. Full replay included dense reconstruction of 818 readouts and checks against available optical lessons. Reused simulations only.

Run `python -m scripts.continual.native_batch cycle_prior 0 1 2 3` and `python -m scripts.continual.cycle_prior_score`. Generation 277.90 CPU seconds and analysis 75.03.
