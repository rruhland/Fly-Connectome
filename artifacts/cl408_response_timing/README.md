# CL408 · Learning how far actual motion trails a command

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/response_timing.py) · [Native comparison](../../scripts/continual/response_timing_trials.py) · [Scoring](../../scripts/continual/response_timing_score.py) · [Evidence](results.json) · [Tests](../../tests/test_response_timing.py)

Fit one regularized linear readout shared by all joints on 70 earlier CL346 movements, separate from the CL387 launches. From three recent encoder increments and their nonlinear transforms, predict the distance from measured joint position to the issued reference. Encoders are rounded to 4,096 counts per revolution. After six self-generated commands compare cumulative issued movement to the reference implied by actual motion. Project the discrepancy onto the mean local rate, obtaining a continuous lead in control periods. At each remaining cycle interpolate a rate and the corresponding cumulative movement at the shifted time on the currently available CL404 motion prediction. Add a quarter of the accumulated command difference. This reuses CL407's visual readout and its online estimation of the scale of reported velocity.

Start from 151 physical cuts on two histories with shared launches. An evaluator weakens actuator gain, bias and force range to 80%, queues commands for two cycles or combines the changes with a 10% tracker speed error. Also test the tracker change alone and the ordinary arm. Reset the queue at the cue. Neither label nor delivered reference reaches the learner. Re-execute all decisions, including the prefix, under native physics. Every joint reading used for estimation matched. Optical packets are replayed through tick ten.

| Legal / stable | Altered body A of 62 | Altered body B of 51 | Ordinary body A of 19 | Ordinary body B of 19 | Combined body and tracker of 51 |
|---|---:|---:|---:|---:|---:|
| Visual adaptation alone | 25/19 | 22/19 | 10/8 | 10/8 | 13/9 |
| Current estimate | 30/25 | 24/20 | 10/8 | 11/8 | 19/15 |
| Decaying carry | 35/27 | 23/19 | 11/8 | 11/7 | 20/15 |
| Prior alone | 32/26 | 25/21 | 9/9 | 9/8 | 20/13 |
| Simple two-tick velocity model | 33/24 | 23/21 | 11/8 | 11/9 | 20/16 |
| Reversed current | 12/9 | 15/10 | 11/9 | 10/9 | 2/0 |
| Constant two-cycle lead | 30/25 | 23/21 | 10/8 | 10/7 | 22/16 |
| Unchanged sensing and command readout | 22/19 | 20/17 | 7/6 | 8/7 | 9/8 |
| Current body only | 19/17 | 20/18 | 6/5 | 10/7 | 4/2 |

**Advance carry for a live check.** Against vision alone on changed bodies it saved eleven and displaced one on A, saved three and displaced two on B. Carry passed the primary screen but failed the separate retention criterion. Relative to current it gained five on A and lost one on B. Current alone failed against simple. Using both estimates beat each adjustment alone on the combined blocks, but a fixed lead with visual adaptation had more wins there. On the twelve first offers of blocks carry returned eleven, same as current and simple, compared with eight visual. These are development comparisons with overlapping inputs. They cannot establish sustained gains.

Under CL161 settings run `python -m scripts.continual.native_batch response_timing_trials 0 1` and `python -m scripts.continual.response_timing_score`. 3,108 branches including prefix and ±1 mm verification. 67.41 worker CPU seconds in 46.52 seconds elapsed.
