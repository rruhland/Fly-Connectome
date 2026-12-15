# CL285 · Correcting the racket changes what a failed stroke means

[Protocol](PROTOCOL.md) · [Paired comparison](../../scripts/continual/wrist_odds.py) · [Results](results.json)

In CL245, a ±.16 rad physical twist plus an equal opposing wrist command agreed with the original signed award on 102/104 inputs. On 46 paired contacts for each sign the median face normal difference was .018° and .024°. Applying the change to the wrist instead of the equipment agreed on 101/104. The physical additivity assumption is a close approximation here.

On the CL283 mixed observations, compare the likelihood of the actual award under the correct **sign** of the .13 rad twist versus the neutral hypothesis. The learner models one full step of .16 rad. Each of 40 inputs is graded at both signs and both table orders. Values are mean natural log likelihood ratios. Positive values favor the true direction. Expected information assumes the earlier practice model gives the correct probabilities. This is an offline use of alternative outcomes and true signs for diagnosis only.

| Action | Predicted | Observed | Regular | Muted | Trials favoring correct sign |
|---|---:|---:|---:|---:|---:|
| Unadjusted | .413 | .535 | .561 | .509 | 152 / 160 |
| Counter-rotated | .726 | .019 | .274 | −.235 | 37 / 160 |
| Symmetric prior, unadjusted | .273 | .266 | .203 | .330 | 90 / 160 |
| Symmetric prior, counter-rotated | .464 | .086 | .360 | −.187 | 24 / 160 |

The unadjusted movement returned 70 and the corrected movement 85. In the learned model **all 90 unadjusted faults** supported the correct sign. **All 75 corrected faults** supported neutral. Even when corrected strokes were legal, only 37/85 supported the correct direction. Corrections provided less average evidence in all three groups. The direction of the discrepancy is strongest on the changed surface. This diagnosis does not establish that every fault should be ignored. The dependence on what the learner did is central.

Run wrist_odds from scripts.continual. About .13 CPU seconds excluding imports.
