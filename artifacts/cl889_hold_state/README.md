# CL889 · A starting pose error explained one shoulder reversal

[Protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/hold_state.py) · [Records](results.json) · [Tests](../../tests/test_lift_credit.py)

**Stop this correction.** Replaying the public Desk 65 readings with [CL888](../cl888_recorded_holds/README.md)'s quiet model produced two notable direction failures. At the start of the 56 hold, the physical shoulder was seven counts above simulation. Relative to that recorded start the simulated destination was four counts lower. The actual change was six counts lower. On 57 the elbow and wrist started aligned but ended five counts apart. Matching the starting pose could not explain their direction errors.

| Activation and interval (ms) | Recorded change | Quiet change | Quiet destination from recorded start | Learned change |
|---|---|---|---|---|
| 56, 633.04–766.15 | −6, −3, −2 | +3, +2, +2 | −4, 0, 0 | −.87, +.92, +.92 |
| 57, 666.09–766.50 | −1, −2, −2 | +1, +3, +3 | −2, +3, +3 | −.42, +2.96, +3 |

Counts in shoulder, elbow, wrist order at the largest discrepancy in each hold. These are previously selected examples. Predict the change in recorded minus simulated position over each of 15 read horizons. Start with earlier R7 evidence and add only completed transitions from R8, including motion outside holds. Each axis supplies an observation of the same linear dependence on present discrepancy and its last increment. This assumes that dependence also applies under an unchanged reference. Only score while commands match the held target.

| Prediction | Maximum vector error ° | Peak magnitude error ° |
|---|---:|---:|
| Quiet displacement | .248 | .119 |
| Quiet destination from recorded start | .454 | .265 |
| No movement | .259 | .259 |
| Position correction | .257 | .130 |
| Velocity correction | .250 | .110 |
| Both | .249 | .124 |
| Both frozen at R7 | .248 | .124 |
| Both from R8 only | .253 | .127 |
| Swapped correction axes | .286 | .134 |

Average over the 59 overlapping windows, equally weighting later activations 52–58. Without 56, both gave .251° vector error vs .239° uncorrected. The measured gap alone gives little information about the future direction of travel. The model was evaluated on known recordings and simulated responses. No controller or live arm change.

Run `python -m scripts.continual.hold_state` with CL888 dependencies. Python CPU .09 s excluding Node.
