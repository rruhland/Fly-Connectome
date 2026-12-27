# CL1807 · The arm's tracking error helps decide which evidence applies

**Tracking how well the arm follows commands reduced average probability error across all four tests. Transfer beyond task-specific learning failed on the full-interval comparison.** The corrected model flagged two of six recorded abrupt changes with two false alarms. It missed all three reversals during unchanged requests. The previous [physical estimator](../cl1595_brake_distance/README.md) detected two with zero false alarms. Preserve the current control and stop behavior.

[Event definition](../cl1806_recoil_risk/README.md) · [Scoring](../../scripts/continual/recoil_tree_score.py) · [Timing review](TIMING.md) · [Correction](../../scripts/continual/recoil_tree_timing.py) · [Corrected results](timing.json.gz)

## What the learner shares

For each motion, accumulate absolute disagreement between observed encoder steps and the last commanded changes. Compare it with the total movement magnitude on both channels. A binary feature records whether the ratio exceeds one third. This represents a factor of two when motion is along a common direction. Four feature orders use binary [context tree weighting](https://doi.org/10.1109/18.382012) to decide how specific a history to use. Each node combines its own estimate and the finer conditional model according to cumulative prediction likelihood. Update on the next encoder observation. No stored task name, identity label or gradient in the shared model. Separate and source deletion comparisons use diagnostic labels.

Apply [CL1716](../cl1716_recorded_reentry/README.md) in chronological order. Score its last two cycles. Follow with 24 previously observed [CL1794](../cl1794_side_play/README.md) camera recovery drops on quick simulated arms, from activation through settling. There are 50 abrupt events among 1,529 opportunities there. The extra panel shares neither optical feedback nor changes to issued movement with this predictor. Retention here is about prediction on recorded movements.

## Correction after independent review

The original paired table inputs used the net of two 60 Hz commands for each 30 Hz encoder interval. The second write can occur after the prediction should have been issued. The original Desk predictor rounded measured changes but used the available decimal angles for the lead calculation. Rounding Desk readings and command positions to counts changed 17 categorical observations. The full-interval check shifts the command boundary to include only the first table write at the current decision and completes the prior pair when available. This changed 8,073 table observations across the four cycles. All eligible axes, times and reversal outcomes were identical. Use the comparison with both corrections for interpretation.

| Prediction evidence | Desk 51–58 | Native table | Simulated bounce | Later 24 |
|---|---:|---:|---:|---:|
| Shared Brier | .03033 | .00537 | .03305 | .02910 |
| Separate by source | .03084 | .00508 | .03290 | .02772 |
| Freeze after cycle two | .03079 | .00548 | .03354 | .03159 |
| Reset every motion | .05824 | .03337 | .05332 | .04753 |
| Remove tracking feature | .03209 | .00683 | .03540 | .03024 |
| Remove peer relation | .03330 | .00526 | .03235 | .02787 |
| Exchange tracking contexts | .10021 | .01449 | .13570 | .12220 |
| Correct / false alarms with shared | 2 / 2 | 75 / 4 | 2 / 3 | 0 / 1 |

The first of 24 later drops scored .04844 vs .07612 starting fresh. Across all 24, starting fresh and then continuing reached .02974. Prior bounce practice alone reached .02772. The shared model missed every event there. Small calibration gains are insufficient for hazard detection. On physical data removing the simulated bounce experience actually improved Brier to .02830.

## Why the original result was fragile

* With both table writes known, the tracking feature marked 5,181 of 5,183 later table opportunities as following the request closely, while all physical and bouncing opportunities went to the other group. This feature almost entirely separated table motion from both kinds of bouncing.
* In that version the shared learner lowered Brier vs the [earlier pooled model](../cl1806_recoil_risk/README.md) on Desk from .13850 to .03084 and reduced false alarms from 25 to one. It detected zero actual reversals. The apparent benefit from Desk on simulated bounce was .0000054. Omitting movement 170922 from grading reversed it. The full-interval check did not support transfer from either source.
* No dedicated calibration labels are required for the tracking feature. A controller or sampling-rate change can alter its meaning even on the same mechanism. It cannot identify an arm by itself.

CPU 8.63 seconds for the first study plus 26.61 for sensitivity checks. No physical experiment or qualifying play.

[Protocol](PROTOCOL.md) · [Results](results.json.gz) · [Code](../../scripts/continual/recoil_tree.py) · [Tests](../../tests/test_recoil_tree.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
.venv/bin/python -m scripts.continual.recoil_tree_score
.venv/bin/python -m scripts.continual.recoil_tree_timing
.venv/bin/python -m pytest -q tests/test_recoil_tree.py
```
