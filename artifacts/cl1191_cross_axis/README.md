# CL1191 · Neighboring command channels failed to transfer

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/cross_axis.py) · [Study](../../scripts/continual/cross_axis_score.py) · [Results](results.json) · [Tests](../../tests/test_hand_prompt.py)

Add two more eight-sample filters per pitch joint, initially zero, to the CL952 response. Learn from observed signed encoder increments, carrying coefficients across activations. Reverse the extra terms at prediction, or supply two duplicate channels from the same joint at equal initial variance. Duplication is equivalent to greater initial uncertainty on that axis. Freeze a copy of the coupled response after setup. The cold coupled comparison begins at scoring with no setup practice.

| Mean absolute nominal lift error over three exchanges, mm | Windows | Ordinary | Coupled | Duplicate | Cold coupled |
|---|---:|---:|---:|---:|---:|
| Desk 65 51–58 after 41–50 | 176 | 1.614 | 1.569 | 1.592 | 1.747 |
| Same, held commands | 32 | 1.597 | 1.658 | 1.557 | 1.553 |
| Desk 65 starting at 51 | 176 | 1.830 | 1.723 | 1.751 | 1.747 |
| Same, held commands | 32 | 1.617 | 1.635 | 1.557 | 1.553 |
| CL1186 measured | 1,101 | 1.295 | 1.315 | 1.263 | 1.323 |
| At second impact | 29 | 2.464 | 2.192 | 2.224 | 1.519 |
| CL1188 lower | 990 | 1.281 | 1.276 | 1.239 | 1.297 |
| At second impact | 30 | 2.173 | 1.990 | 1.998 | 1.886 |

On recorded activations after earlier practice, freezing scored 1.567. Removing the most favorable later activation from scoring left −.002 mm gain vs ordinary. The coupled model improved individual joint error on both recorded splits, but duplicated inputs won on both full simulated histories. Reject for control. [CL1192](../cl1192_body_evidence/README.md) isolates the effect of confidence.

Use the actual commands over each window and no intervening updates. Contact time selects evaluation windows only, within half an exchange. Lift is a projection at the nominal ready pose. The prerecorded inputs, including later commands, cannot establish mechanical coupling or the effect of a different action. No hardware access. Run `python -m scripts.continual.cross_axis_score` with the Desk 65 Git object. Python CPU 3.95 s.
