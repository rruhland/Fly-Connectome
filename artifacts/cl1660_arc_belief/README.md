# CL1660 · Learning how much of a trajectory repeats

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/arc_belief.py) · [Replay](../../scripts/continual/arc_belief_score.py) · [Fit](fit.json) · [Forecasts](results.json.gz) · [Tests](../../tests/test_arc_belief.py) · [Control test](../cl1663_arc_consequence/README.md)

**Earlier experience improved the first joint forecast of sideways displacement and height on the public Desk recordings. A simple average was much better for sideways displacement alone.** With one more image the learned dependence between positions made a larger difference. Benefits depended on both the release distribution and which coordinate was needed. No real control was attempted.

## What is being shared?

Use the first observed descent after activation to a gap below 4.5 held ball radii, falling by at least .45 radius between consecutive valid marks within 85 ms. From the recent three positions predict lateral displacement and gap over the next six camera slots. A ridge regression supplies the starting mean. Learn the residual covariance within a flight and the cross covariance of errors in distinct flights from the same history. Project the shared part into the range zero to 85% of the total in whitened coordinates. Store a Gaussian estimate of the common error separately from the error specific to the current attempt. Every delivered position updates both. Keep the common marginal and discard the private component at the next attempt. The same update can process incomplete arcs without filling gaps. No setup identity in the observations.

This applies covariance conditioning, as discussed in [CL670](../cl670_joint_conditioning/README.md), to measurements that have yet to arrive. The two timescales are a modeling assumption. In the fitted prior 13% of sixth-image lateral variance and 46% of vertical variance were treated as shared. The model learned these fractions on 118 readable approaches out of 120 public practice offers. The two CL1442 histories reuse 32 seed IDs, CL1502 and CL1508 share twelve, and CL1519 supplies 24 offers.

## Early predictions

Mean absolute errors in held radii for lateral displacement / vertical gap at the sixth image, 192–208 ms after the anchor. Count later forecasts with at least one prior labeled release. The anchor forecasts are made before incorporating any later marks in that flight. Reset at this moment is the practiced regression. Mean adds the average of earlier final residuals to the reset prediction. Wrong reverses the shared mean. Axes removes covariances between coordinates. Intervals are paired within setups. The two CL1546 clocks reuse the same launches.

| Later forecasts | Count | Reset | Shared | Axes | Wrong | Mean |
|---|---:|---|---|---|---|---|
| [Desk 65](https://github.com/rruhland/Fly-Connectome/tree/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65) | 7 | 1.56 / 2.38 | 1.30 / 1.59 | 1.04 / 1.59 | 1.82 / 4.48 | .43 / 1.99 |
| CL1546 even | 12 | 1.28 / 2.15 | 1.10 / 2.34 | 1.11 / 2.34 | 1.51 / 3.21 | .75 / 2.74 |
| CL1546 locked | 12 | 1.09 / 2.19 | .75 / 2.42 | .85 / 2.43 | 1.46 / 3.40 | .57 / 2.77 |
| CL1570 mixed | 17 | 1.15 / 1.84 | 1.20 / 1.95 | 1.18 / 1.97 | 1.20 / 1.84 | 1.51 / 2.13 |
| CL1652 switch | 18 | 1.66 / 1.52 | 1.44 / 1.67 | 1.51 / 1.68 | 1.89 / 1.42 | 1.26 / 1.76 |

The registered 10% improvement and vertical tolerance passed on Desk, even and switch. Locked narrowly exceeded the vertical tolerance. On switch simply predicting zero lateral displacement gave 1.21, better than the learned first forecast. On the first real attempt the initial lateral and vertical errors were about 1.2 and 4.0 radii. There was no earlier Desk information for calibration.

After one additional frame, later Desk errors were .57 / 3.74 reset, .47 / 1.57 shared and .36 / 1.58 separated. After two they were .47 / 3.33, .47 / 1.77 and .46 / 1.74. The gain in vertical prediction persisted, while the lateral benefit shrank. On switch after two slots lateral errors were .48 reset and .42 shared. Eleven of 22 switch anchors had a missing observation in the first two slots. Some slots shared a read. Multiple forecasts do not imply separate motor opportunities.

On simulation the anchor preceded 21 of 21 observed second contacts on switch by at least four 30 Hz control periods. After two more slots, 15 still had that much time. These times come from the evaluator. All 83 anchored forecasts across all five streams had readable targets. Three mixed and two switch releases had no anchor. The target is an optical measurement at a specified horizon. A ball can arrive much earlier or later.

## Real camera availability and sensitivity

The [post hoc audit](audit.json) uses [the original recorded retention flag](../../scripts/continual/arc_belief_audit.py). Six of the eight anchor positions were excluded by the physical player's filter. Their apparent radii were 1.50–1.61 times the held radius. Masking all unretained positions, including preceding frames, kept only the 56 cue at the same time. The other seven appeared 33–301 ms later. A later cue may already be on another flight. The public raw marks can support a retrospective forecasting test, but they would need a validated observation path in live play. The audit does not authorize motion from a rejected mark.

Omitting setup 3 from switch removed the first lateral advantage, 1.259 reset vs 1.260 shared. The even and locked comparisons retained the direction of improvement under each omission. Run `python -m scripts.continual.arc_belief_audit` after the main score for these checks, .44 CPU seconds.

## Return after another setup

Take the first three offers in each CL1652 installation, the first three in the next one cyclically and then the original installation's last three. Keep the same ten scored returns in every comparison, including the first after switching. Shared errors at the anchor were 1.26 / 1.32 after this sequence, 1.28 / 1.37 skipping the intervening setup, 1.42 / 1.33 deleting the initial three and 1.53 / 1.45 starting the return block without either. This was one continuous posterior without task recognition. It did not demonstrate retrieval of an individual setup. These are development forecasts on archived actions. See the outcome checks in CL1663.

In the CL1652 environment use `python -m scripts.continual.arc_belief_score train` and then the same command without `train` in a copy without the generated files. Retain the pinned public Git object. Recorded CPU seconds were 1.15 and 2.12. Tests match streaming conditioning to a direct joint Gaussian solve.
