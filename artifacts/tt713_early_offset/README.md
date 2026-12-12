# Learning to anticipate the arm's own forecast

**Earlier experience accelerated acquisition of this prediction. The warning failed.** The carried predictor at +5 had 770 mm² squared vector error over the first 100 practice arrivals vs 1,035 from scratch, a 26% reduction. After practice the carried predictor achieved 738 on the second panel vs 891 frozen. The learner without the prior eventually caught up and slightly surpassed carry. This establishes a short-lived head start on a prediction task. No improvement in play or retention is inferred.

| TT710 at cue +5 | Mean squared vector error | Aligned / 41 rim | Flags | Caught / 24 faults | Fault AUC |
|---|---:|---:|---:|---:|---:|
| Carry | 738 | 38 | 47 | 10 | .663 |
| From scratch | 722 | 40 | 29 | 9 | .653 |
| Frozen | 891 | 38 | 64 | 10 | .705 |

A predictor trained on binary outcomes since TT708 reached .740 fault AUC. The carried offset model at the initial cue caught 11 faults with AUC .649 and had no early learning advantage. The +5 target requires 12 caught and AUC .75. Good direction prediction on the retrospectively identified rim subgroup alone does not allow a causal intervention on that subgroup. The two forecast comparisons took 2.13 CPU seconds after data loading.

A learner can generate a teaching signal from observations made later in the same movement, regardless of the score. The target here is the signed vector from the paddle center to the estimated contact in the surface plane, together with its length. The target is produced by the public optical and learned body models at cue +10. Its accuracy as a forecast of actual contact is a separate question.

At cue +5 the predictor reads only the latest incoming visual estimate, the projected crossing, and the present and prior body readings and integrated references. An additional test uses only the first cue. Each predictor processes a fixed random rectified feature map with recursive least squares. The predictor makes its prediction before updating. A separate output trained on actual public faults provides a binary comparison.

The prior comes from [620 earlier TT678 receipts](../tt678_followup_bank/README.md) with distinct release and parent IDs from the two historical panels. Compare continual prediction on TT708 and then TT710 to predictions frozen after TT678, and to training from scratch on TT708 and TT710 with only the earlier input normalization. Threshold 50 mm for a warning, 60 mm at +10 for a rim target. Alignment means a positive dot product with the future offset. Squared error is the mean squared length of the three-dimensional error vector in square millimeters. No action changes occur here.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt713_early_offset.py)

```bash
python -m scripts.experimental.tt713_early_offset run
```
