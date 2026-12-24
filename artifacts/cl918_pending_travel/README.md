# CL918 · The simulated arm was easier to predict during a hold

[Protocol](PROTOCOL.md) · [Delay learner](../../scripts/continual/pending_travel.py) · [Evaluation](../../scripts/continual/pending_travel_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_pending_travel.py) · [Public recordings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

**Reject the table delay model for control.** With a constant target the table-initialized model got the sign of three-exchange travel right on 156 of 185 resolved simulated pitch movements and 36 of 69 recorded physical ones. A prediction of no change did better on the real records in absolute error. A reading is resolved at one encoder count. Overlapping windows share evidence. An error averaged over axes cannot certify stopping.

Fit each pitch joint's response to eight reference changes on CL909, grouping pairs of 60 Hz controls. Transfer only those weights to 30 Hz. Fit five possible onset delays per joint, updating each by recursive ridge regression and changing its probability from prediction errors at a .20° scale. The estimator can place different weights on late and weak responses. There is no proof that those causes are identifiable. Compare identical delay learning from a generic impulse or rotated table weights, and updating unshifted models. Commands is the [CL903](../cl903_feedback_state/README.md) command-only baseline.

| Signed travel MAE, degrees | Table delays | Rotated | Generic delays | Table direct | Commands | Still |
|---|---:|---:|---:|---:|---:|---:|
| Real first five exchanges | .0876 | .0924 | .0862 | .1110 | .1016 | .2036 |
| Real all one-step | .0910 | .0917 | .0901 | .0952 | .0929 | .1335 |
| Real three-step holds | .1543 | .1549 | .1541 | .1539 | .1504 | .1141 |
| Bounce sim first five | .0441 | .0424 | .0359 | .0892 | .0628 | .0560 |
| Bounce sim all one-step | .0533 | .0522 | .0537 | .0636 | .0604 | .1565 |
| Bounce sim three-step holds | .0347 | .0343 | .0346 | .0350 | .0344 | .0691 |
| Different bounce commands | .1016 | .1062 | .0955 | .2669 | .1953 | .1143 |
| Different table commands | .4616 | .4904 | .5265 | .3163 | .4172 | .5686 |

Across real Desk 65 activations 51–58 retain memory and clear transient inputs. On [CL902](../cl902_ready_response/README.md), restart on each of ten activated releases in warm and cold play. Two missed releases supplied no trajectories. Holds include stopped periods and require unchanged references on all three axes. The evaluator uses later commands solely to identify held windows. Score 37 holds in seven real activations and 258 in 13 simulated play histories, weighting each contributing history equally. The 197 real and 1,072 simulated one-step intervals include all active histories.

For action effects, freeze the estimate before the first different pitch write. Supply both command sequences offline and grade their predicted signed difference in motion after three exchanges. On ten paired bounce offers, table and generic delays each got 20 of 24 resolved directions right. On 118 paired [CL910](../cl910_travel_calibration/README.md) approaches including two drives they each got 256 of 260 right. Table uses integrated command increments at 30 Hz and starts with no feedback, so the direct table prior has an advantage there. The command pairs and future tapes are diagnostic. None of the four transfer gates passed.

The public logs have variable clock spacing. The simulated body incorporates previous physical evidence. No new hardware movement or skill test. An independent review by body_feedback suggested the movement contrast. Run `python -m scripts.continual.pending_travel_score` with the pinned public Git object. Recorded Python CPU 1.98 seconds.
