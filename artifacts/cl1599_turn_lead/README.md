# CL1599 · What does one more encoder reading tell us about a reversal?

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/turn_lead.py) · [Scoring](../../scripts/continual/turn_lead_score.py) · [Predictions and hashes](results.json.gz) · [Timing audit plan](TIMING.md) · [Timing audit](../../scripts/continual/turn_lead_timing.py) · [Audit data and hashes](timing.json.gz) · [Tests](../../tests/test_turn_lead.py)

**One read before a possible turn, the learner identified one of twelve turns and gave five false alerts.** Waiting for the next encoder reading raised detections to seven. All seven were on changing commands. The learner still missed every turn with the pitch requests held. Reject this predictor for control.

## What was forecast

[CL1595](../cl1595_brake_distance/README.md) found continued motion on both sides of three previously known abrupt shoulder reversals. Predict signed displacement over two reads approaching a possible extremum and two reads leaving it. A turn requires opposite signs with at least three encoder counts of travel on both sides. An adverse one-count change to the central sample would still leave two counts on each side. These longer displacements can include pauses and need not pinpoint an extremum.

Make each prediction one read before the center, when only the first of four increments is known. The center follows in median 33.34 ms, the last endpoint in 99.99 ms. The model sees no later requests. Direct indexing of the recordings reproduced all 519 targets, selected donor displacements and nearest distances. It learns the paired remaining displacements only after their last reading. Compare recent encoder movement, tracking gap and request changes per joint after normalizing their combined length. Recall up to three similar trajectories, one per prior or ongoing activation. Scale their future displacements to the query length and retain each as a joint prediction of both legs. Alert at .5 weighted probability. The raw control matches on the original counts and reuses the original future movements.

Use public Desk 65 activations 41–50 then score 51–58 in order. The 519 complete pitch windows exclude 72 unfinished forecasts at the ends of activations. Combining adjacent centers within a joint gives eleven runs. Six centers come from 56. Seven were at the shoulder, four at the elbow and one at the wrist. Only three had identical pitch requests at the center and the preceding read. These were precisely the three known held events. Two also kept the same requests from two reads before through one read after the center. Neither future requests nor a hold label select trajectories.

## One read before the center

Energy score measures the predicted pair of displacements in counts. It is the mean distance of a sample from the measured pair minus half the mean distance between two independently drawn samples. Smaller is better. Errors are mean absolute differences in counts between the weighted mean and each signed displacement. Brier loss uses every window, including quiet ones.

| Model | Energy | Approach error | Departure error | Brier | True / false |
|---|---:|---:|---:|---:|---:|
| Carry with scaling | 1.745 | .992 | 1.600 | .02129 | 1 / 5 |
| Raw | 1.714 | .971 | 1.555 | .02136 | 1 / 3 |
| Frozen after 50 | 2.022 | 1.099 | 1.861 | .01947 | 2 / 4 |
| Start on 51 | 2.195 | 1.207 | 1.886 | .02382 | 1 / 3 |
| Clear each movement | 4.268 | 1.948 | 3.412 | .02119 | 2 / 1 |
| Invert remembered future | 6.511 | 3.131 | 5.790 | .05430 | 0 / 20 |
| Elapsed time alone | 2.912 | 1.637 | 2.866 | .02591 | 1 / 5 |
| No further motion | 3.728 | 1.634 | 2.927 | .02312 | 0 / 0 |
| Constant velocity | 4.926 | 1.565 | 4.403 | .02312 | 0 / 0 |

The scaled model lost to raw on energy score after any single activation was removed from grading. It won on the first five windows per axis, 1.921 vs 1.947, and lost on the first activation, 1.812 vs 1.763. For 195 held centers, energy was 1.296 vs 1.173, with one vs zero false alerts and neither detecting a turn. Elapsed time caught one and gave two false alerts on holds. For the 111 windows with all three future intervals continuing the previous target, no further motion gave 1.042 vs 1.205 scaled and .946 raw.

Using unrounded inputs preserved one correct and five false alerts. Perturbing only the current query measurement by +1 count gave one and five, −1 gave four and eight. At ±1 read timing tolerance two alerts covered three centers, including two consecutive elbow windows in 56. Alerts are dependent and this tolerance cannot make a late decision early.

## What experience transferred

| Held shoulder center | Observed | Scaled mean | Risk | Donor activation and decision read, in order of weight |
|---|---|---|---:|---|
| 51 / 8 | −11 → +3 | −9.37 → +.74 | .150 | 41 / 7, 47 / 7, 49 / 6 |
| 52 / 8 | −10 → +3 | −9.28 → −1.34 | .000 | 44 / 6, 41 / 6, 51 / 6 |
| 56 / 23 | −4 → +3 | −2.16 → +.86 | .000 | 47 / 7, 49 / 7, 43 / 6 |

On 52, decision 7 retrieved read 6 of 51. That donor's later displacement was negative. One read later the model retrieved 51 read 7, assigned it .507 weight and called a turn at 52 read 9. The actual displacement then was −3 → +2. On 53 read 8, the two previous turns gave .672 reversal probability, again followed by just +2. On 55 read 8, retrieving 51 read 8 displaced a correct call on −5 → +4. Removing 51 and 52 from the experience used for 53–58 removed the false call on 53 and recovered the true one on 55. Those were the only threshold changes in 384 windows. Brier loss improved .02281 → .01884 while energy score worsened 1.767 → 1.905.

## Separate the extra measurement from the new request

The [supplemental audit](TIMING.md) followed the observed timing difference. At the center use the now known incoming displacement first, preserving the earlier departure predictions. Then retrieve with the newest encoders and completed labels, initially representing the newest request as unchanged. Finally supply the actual request.

| Available information | True / false | Held true / false | Departure error | Brier |
|---|---:|---:|---:|---:|
| One read early | 1 / 5 | 0 / 1 | 1.600 | .02129 |
| Insert measured approach only | 4 / 7 | 0 / 2 | 1.600 | .01980 |
| Retrieve again, mask newest request | 7 / 3 | 0 / 0 | 1.753 | .01684 |
| Retrieve again, include newest request | 7 / 2 | 0 / 0 | 1.495 | .01522 |
| Delay requests in both query and examples | 7 / 3 | 0 / 1 | 1.619 | .01529 |

No true call was displaced in these comparisons. Revealing the newest request removed two false calls and added one, with identical estimates on unchanged requests. The full later estimate gave zero probability on all three held turns. The direct control knows half the trajectory. Its extra detections cannot support an earlier action. The logs reflect one practiced controller per group, movement under subsequent commands and only three pitch axes. There is no identification of a physical cause, safe stopping time or gameplay gain.

With the public Git object and CL1595 present and outputs absent, run `python -m scripts.continual.turn_lead_score`, then `python -m scripts.continual.turn_lead_timing`. Python CPU 7.00 s and 2.46 s. Five tests passed.
