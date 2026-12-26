# CL1601 · Updating from the arm’s own movements

[Protocol](PROTOCOL.md) · [Feedback study](../../scripts/continual/recurrent_drive.py) · [Results](results.json.gz) · [Tests](../../tests/test_recurrent_drive.py)

**With live encoder updates the new readout tied the reference at 44 powered hits, with 10 rapid measured turns versus 53.** The sum of worst scores across signs was 38 against 40. Peak travel after expiry also rose. Keep it as a motion research candidate. No promotion to live vision.

[CL1600](../cl1600_monotone_drive/README.md) trained the joint rates. This study supplies only previous commands and the resulting encoder readings to an online recursive least squares estimate of three joint responses. Use the sum of the first three impulse coefficients for each axis. Clear the recent command history at each activation. Learn during motion and from subsequent observations after expiry. The action never sees the underlying response model, disturbance, collision or grade. The optical estimates, Ready references, other axes and active windows remain archived. All first decisions start with the same table prior where a new history begins.

Carry uses the estimate every exchange. Snapshot learns on the same schedule, while the pitch readout uses the estimate at activation until the next attempt. Reset discards earlier activations. Fixed retains the initial model. Running updates a joint only when its last two requested changes were nonzero and in the same direction. The older reference retains its own live feedback. Recompute commands, encoder readings and impacts on nominal histories, and independently change the sign of the settling stress or remove it throughout a group. The worst score is the sum of individual minima. Constant and combined laws use the same 24 releases.

| Player | Constant hits / worst | Combined hits / worst | Pairs by panel | Rapid turns by panel | Peak travel after expiry ° |
|---|---:|---:|---:|---:|---:|
| Original | 20 / 18 | 24 / 22 | 0 / 6 | 25 / 28 | 2.06 / 2.45 |
| Carry | 20 / 17 | 24 / 21 | 1 / 7 | 6 / 4 | 2.88 / 2.93 |
| Snapshot | 19 / 17 | 23 / 20 | 1 / 7 | 6 / 4 | 2.88 / 2.93 |
| Reset | 18 / 16 | 24 / 22 | 2 / 7 | 6 / 3 | 3.00 / 3.07 |
| Fixed | 18 / 15 | 23 / 18 | 2 / 7 | 6 / 3 | 2.86 / 2.95 |
| Running | 20 / 17 | 24 / 21 | 1 / 7 | 6 / 4 | 2.90 / 2.93 |

Carry recovered 155510 combined vs the stale readings in CL1600. It beat snapshot there on the first offer, when no preceding offers could have helped. On constant, carry beat reset on 155503, 155511 and 155520 and lost a pair on 155502. On combined, those two controllers tied on every nominal score. No triples or fours. Both original and carry got one on all first constant releases and 2, 1, 1, 1 on combined. The three-hit pooled nominal advantage over fixed includes both current- and earlier-offer learning.

Measured speed with carry was 18.85 and 18.45°/s vs 17.00 and 16.54 for the reference. Median jerk per speed fell from 555 to 437 and 565 to 414 s⁻². Bounds on the change of rate apply to active writes. At the mandatory hold, both reference and carry had five of 44 active endings from more than four counts per exchange to zero. Both peak travel cases had an eight-count final increment. See the [independent window check](../cl1603_revisit_credit/window.json). Do not infer a quiet physical stop.

Run `python -m scripts.continual.recurrent_drive` with output absent. CPU 19.32 seconds. [CL1602](../cl1602_response_revisit/README.md) tests earlier experience on changing bodies.
