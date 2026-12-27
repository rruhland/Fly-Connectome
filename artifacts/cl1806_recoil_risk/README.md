# CL1806 · The shoulder reversal problem depends on which arm is moving

**Combining all three motor histories gave 25 false alarms on the later physical records.** Learning only on that source produced one and missed five of the six actual reversals. Neither approach beat the previous physical motion forecast. See [CL1807](../cl1807_recoil_tree/README.md) for the subsequent learner and the correction to the table timing.

[Score program](../../scripts/continual/recoil_risk_score.py) · [Interleaved movements](../cl1716_recorded_reentry/README.md) · [Reference on the physical arm](../cl1595_brake_distance/README.md)

## A prediction before receiving the next encoder report

The earlier six known physical reversals on 51–58 were negative-to-positive shoulder changes. That observation informed the model, so this is a development comparison. A qualifying event needs a movement of at least two encoder counts immediately followed by two or more counts in the opposite direction. Include each pitch joint after a qualifying movement, including during unchanged pitch commands. The indicator for unchanged commands refers to the current write. Do not infer a stopped blade or mechanical cause.

Interleave 228 table approaches, 24 simulated bounce motions and 18 public Desk activations over four cycles. Give each model the current pitch commands and measurements. Estimate event likelihoods separately for joint and direction together, whether each peer is moving with or against this joint, speed band, command direction and remaining movement relative to the command. Learn class counts after the next read. Separate training and selective sharing use task labels as controls. Fixed keeps the first two cycles. No contact labels or observed future travel as predictors.

The archived table inputs group two 60 Hz writes per 30 Hz pair. The second may become known only during the interval. The numbers below condition on both writes. [Follow-up check](../cl1807_recoil_tree/TIMING.md) includes a full-interval version for the new predictor, which changes the transfer result. All scoring is predictive and uses fixed movements.

## Last two cycles

Brier score is mean squared error on event probabilities, lower is better. The alarm point is .5. The event counts were six in 181 eligible Desk intervals, 26 in 676 simulated bounce opportunities, and 103 in 5,183 table opportunities. Axes share exposures, so opportunities are dependent.

| Evidence used | Desk Brier | Real correct / false | Real average precision | Bounce Brier | Table Brier |
|---|---:|---:|---:|---:|---:|
| Previous CL1406 | .02094 | 2 / 0 | .496 | — | — |
| Reset each movement | .07089 | 1 / 16 | .096 | .06041 | .02187 |
| Separate and frozen | .02508 | 0 / 0 | .518 | .03921 | .00490 |
| Separate updating | .02632 | 1 / 1 | .377 | .04091 | .00483 |
| Share joint history | .02855 | 1 / 1 | .270 | .04004 | .00483 |
| Share motion relations | .12314 | 3 / 24 | .194 | .22199 | .00451 |
| Share everything | .13850 | 3 / 25 | .108 | .19485 | .00431 |
| Separate without peer information | .02934 | 0 / 0 | .268 | .03781 | .00490 |
| Separate without axis or direction | .03020 | 0 / 0 | .222 | .03619 | .00488 |

On the three real events during unchanged requests, pooled learning detected one with two false alarms. Separate and CL1406 both missed all three with no false alarms. Swapping joint associations worsened physical Brier to .03215. The pooled improvement on the table did not carry to either bouncing history. No new control policy. CPU 2.93 seconds.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/recoil_risk.py) · [Tests](../../tests/test_recoil_risk.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.recoil_risk_score
.venv/bin/python -m pytest -q tests/test_recoil_risk.py
```
