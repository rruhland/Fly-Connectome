# CL1570 · Choosing a learned movement from rebound timing

[Protocol](PROTOCOL.md) · [Practice and active play](../../scripts/continual/settle_credit.py) · [Motor](../../scripts/continual/settle_credit.cjs) · [Verification](../../scripts/continual/settle_credit_score.py) · [Results](results.json) · [Tests](../../tests/test_settle_credit.py)

**The new movement produced four consecutive powered strikes on a fresh .84 release. Neither timing rule improved total performance.** The learned rules displaced existing pairs, and carrying the new error estimate lost one pair directly. Reject both for deployment. Inspect [single changes](../cl1572_credit_horizon/README.md) to distinguish a useful movement from the effect of earlier experience.

## Acquisition and online decisions

On 41 readable [practice](../cl1568_return_motion/README.md) trajectories with a first rise and another visible low, predict the interval between the two lows by ridge regression from first-rise optical features. Estimate the value of applying the practice correction by averaging the differences in powered scores at nearby observed intervals with a Gaussian weight of width 32 ms and one prior example at the practice mean. Apply it when its estimated advantage exceeds that mean. The targets comprise nine gains and zero losses, measured on practice itself. This learner has seen no negative examples of displacing a win.

During play, keep the [CL1530](../cl1530_stopping_play/README.md) instant body learner, camera preparation, online updates and braking. Feed the learned adjustment to the clipped rate before final braking, with step, acceleration and travel limits intact. The lateral forecast comes from the side camera. The actor receives no privileged reference trajectory or time of impact. The online variant adds the mean past public duration error in that installation, including a zero prior, updating whenever both marks were visible. Duration is an optical proxy. Simulator scores have no role in that update.

Four installations, six fresh drops then one hold each. Reverse horizontal direction and switch material together for drops three and four, then restore both. Spin assigned separately. Counterbalance the initial material. Use irregular host timing with even camera exposures. This panel cannot separate the effects of changing material and direction.

| Response | Used | Hits | Scoring drops | Pairs | Three or more | .62 / .84 hits | Rapid measured turns |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | 23 | 18 | 4 | 1 | 11 / 12 | 13 |
| Whenever readable | 19 | 23 | 16 | 4 | 2 | 10 / 13 | 20 |
| Prior timing | 9 | 21 | 15 | 3 | 2 | 8 / 13 | 14 |
| Timing with updates | 11 | 21 | 15 | 3 | 2 | 9 / 12 | 14 |

Hits count consecutive powered contacts from the second, requiring upward speed over 50 mm/s and at least 45 mm rise before expiry. Ordinary contacts were 81, 72, 76 and 76. Median one throughout. No eights. Each arm had three unactivated drops and zero active holds. Two of four first attempts scored with base and one with the other players. Powered totals on opening, changed, restored blocks were 8/7/8 base, 6/6/11 always, 7/5/9 prior and 7/5/9 online. On 157023 every player using the new movement reached four versus two for base.

Only 157005 and 157029 differed in use between prior and online. The former cost a pair (estimated duration 269 → 291 ms), the latter tied. On 157033 both left the response off, yet online recovered a pair. That difference reflects earlier actions. [CL1575](../cl1575_arm_swap/README.md) tests the role of the arm learner. On 157030 the change lost the readable interval as well as the powered return. On the 15 labels available to all four, absolute duration errors averaged 30.38, 32.09, 32.04 and 32.72 ms respectively. Missing labels depend on action.

## Transfer and verification

Both timing rules stayed off for all eight historical Desk 65 recordings. Error increased from 42.53 ms to 44.28 ms with updating. Four measured intervals were shorter than the 224 ms minimum in practice. These data provide no evidence that the movement would help on hardware. The real recordings use different movements. No real commands sent.

Independent verification rebuilt 2,275 active decisions and 16,256 mechanical records including repeated histories. Exposure checks, encoder updates, rate changes and bounds passed. In a disposable checkout without outputs, use the [CL1568 environment](../cl1568_return_motion/README.md) and the Desk Git object used by [CL1564](../cl1564_return_view/README.md). Run `python -m scripts.continual.settle_credit fit`, then `python -m scripts.continual.settle_credit G` for G from 0 through 3, then `python -m scripts.continual.settle_credit_score`. Recorded CPU seconds 2.01, 622.62 and 32.24.
