# CL1568 · Steering after a visible rebound

[Protocol](PROTOCOL.md) · [Motor and practice](../../scripts/continual/rise_motor.py) · [Fit](fit.json) · [Evaluation](../../scripts/continual/rise_motor_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_rise_motor.py)

**Practice gained nine powered hits without losing one. Transfer tied on constant rebound and lost one hit on the combined surface.** Reject this correction as a general replacement. New lateral information helped distinguish movements on the practice distribution. On the combined surface every score change occurred even if the forecast was replaced by zero or reflected about the center.

## Action and training

The [CL1564](../cl1564_return_view/README.md) first visible rise yields a time of availability and lateral forecast. Learn an adjustment of up to three encoder counts to each pitch increment, sharing a 36-parameter readout across shoulder, elbow and wrist. Four smooth functions of estimated time to the second impact weight nine inputs including forecast, magnitude, image rise, learned response, origin and joint index. Apply ordinary speed and rate-change limits. Preserve the trial's position envelopes, and [CL1530](../cl1530_stopping_play/README.md) braking on the newer evaluation histories. No open-loop movement library or online search added.

Offline practice uses matched simulated scoring on the 56 [CL1513](../cl1513_paired_lift/README.md) and [CL1521](../cl1521_preload_feedback/README.md) histories. Use 38 generations of 52 proposals, updating the parameter distribution from the best nine. Reward consecutive strikes and extra pairs, margin at contacts two and three, and lower movement variation. Charge lost hits relative to the original. The 1502 and 1508 sets intentionally reuse some seeds with different launches. The release label and simulated outcome stay outside the readout. Five practice hits had no eligible change and are included in totals.

## What transferred

Powered counts are consecutive from contact two, with more than 50 mm/s upward speed and rise of at least 45 mm before expiry. Each cell gives total / offers reaching two / offers reaching three. Include missed starts. No run reached four. For each sign stress keep issued motion and change only simulated initial x spin by ±1 rad/s.

| Readout | Practice, 56 | Fixed .62, 24 | Combined, 24 |
|---|---:|---:|---:|
| Original | 54 / 8 / 0 | 20 / 0 / 0 | 24 / 6 / 0 |
| Learned | 63 / 12 / 5 | 20 / 1 / 0 | 23 / 4 / 0 |
| Lateral input zero | 61 / 10 / 5 | 19 / 1 / 0 | 23 / 4 / 0 |
| Lateral input reversed | 57 / 9 / 2 | 20 / 1 / 0 | 23 / 4 / 0 |
| Linear extrapolation | 63 / 12 / 5 | 20 / 1 / 0 | 24 / 5 / 0 |
| Running forecast correction | 63 / 12 / 5 | 20 / 1 / 0 | 23 / 4 / 0 |

The [CL1557](../cl1557_flight_exchange/README.md) screens use the same 24 releases, two laws, four familiar installations and a different braking and arm estimator. Conditional on each archived trajectory they preserve 19 opportunities per law with the necessary marks. Under the minimum score across the three spin settings per drop, original vs learned was 52 → 59 practice, 19 → 18 fixed and 24 → 22 combined.

All nine nominal practice gains involved lower second-contact lift. Eight occurred on .84, including all five triples. The changed motion may leave more scope for later acceleration. Under fixed .62 on 155501 the second rise fell from 71.6 to 67.9 mm and the third went from 43.4 to 47.7 mm. On 155515 even the second rise fell below 45 mm. Combined gained 155511 at 75.4 mm off center, with just .6 mm of nominal clearance, and lost pairs on 155502 and 155506.

Measured rapid reversals on individual active windows changed from 56 to 52 practice, 25 to 28 fixed, 28 to 20 combined. Median speeds in °/s were 17.08 → 17.07, 17.00 → 16.77 and 16.54 → 15.80. Median jerk/speed was 546 → 545, 555 → 559 and 565 → 562 s⁻². No consistent smoothness benefit. Per-drop data include all deadlines, commands after the cue, exposures through the source histories, controls, measured and issued motion, post-command travel and thresholds.

All 104 unchanged trajectories and collision histories were reconstructed. After a change the optical signals, encoder-based estimated responses and expiry remain those from the original player. This is assisted practice and a development screen. [CL1570](../cl1570_settle_credit/README.md) tests availability and a new timing-dependent transfer rule in active simulation.

With outputs absent in a disposable checkout, run `python -m scripts.continual.rise_motor` then `python -m scripts.continual.rise_motor_score`. CPU 28.36 and 7.86 seconds. The first run used a conflicting historic module filename. Restored the historic file byte for byte, renamed the new modules and regenerated their artifacts. The first run (27.45 and 7.29 seconds) matched all weights, training progress, trajectories, outcomes and summaries.
