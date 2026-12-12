# Can learned impact regions identify which motion worked?

**Stop before using the score to control the arm.** A nonlinear award model ranked an achieved successful impact above a failed impact on 82.6% of comparisons averaged by parent, short of 85%. With the encoder trajectory predicted from commanded reference changes, accuracy fell to 77.8%, short of 80%.

| Score | Correct order |
|---|---:|
| Smaller predicted paddle offset | 60.1% |
| Closer to mean successful orientation and velocity | 65.6% |
| Learned region from orientation and speed alone | 63.3% |
| Coupled offset, face, speed and estimated departure | 82.6% |
| Coupled with within-parent label permutation | 67.3% |
| Coupled with forecast encoder trajectory | 77.8% |
| TT707 nominal evaluator given signed controls | 94.7% |

An independent Sol review proposed learning a set of good coupled impacts beyond [TT531](../tt531_impact_contract/README.md)'s mean teacher goal. Of 832 native TT707 interventions, 820 had at least 21 packets and 525 were successful. Use eight parent-disjoint folds and average the 1,108 contrasting pairs first within each of 39 mixed parents. Fit a Gaussian kernel ridge predictor on awards. Use the incoming optical estimate at +10 and TT395 calibrated blade poses on achieved encoders over the next ten ticks. The forecast comparison trains a TT689 response model on training parents and supplies the ten actual reference changes. Both scores are retrospective. The learned model sees no native contact labels or outbound camera inputs. The achieved body samples may include response to a collision. No actuator policy is trained.

Archive processing and fitting took 3.2 CPU seconds. This is a different test from the physical teacher intervention on TT708.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt739_impact_set.py)

```bash
python -m scripts.experimental.tt739_impact_set run
```
