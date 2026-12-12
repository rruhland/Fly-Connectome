# Does the early warning work one arrival at a time?

**Stop the warning.** The model trained to recognize failed recovery caught 5/24 actual TT553 faults on 178 separate TT571 arrivals. The 13 flagged shots failed 2.85 times as often as the average, but 19 faults went undetected. ROC AUC was .631. The gate required at least nine detections and .70 AUC.

| Label used to teach the model | Flagged TT568 | Faults caught | Flagged TT571 | Faults caught | TT571 AUC |
|---|---:|---:|---:|---:|---:|
| Unresolved after TT680 practice | 21/148 | 9/24 | 13/178 | 5/24 | .631 |
| Native pupil fault | 21/148 | 7/24 | 13/178 | 5/24 | .617 |
| TT655 modeled fault | 22/148 | 8/24 | 18/178 | 5/24 | .646 |

For each model, form six training folds on 620 TT678 receipts, keeping every parent together. Fit on oblique receipts outside the fold, then score every held receipt, including ordinary flights. Use the 80th percentile of pooled training scores as a fixed threshold. Fit a final model from all 217 oblique receipts. During evaluation each classifier receives only the current camera and encoder readings, the preceding joint positions and integrated reference at cue +5. The evaluation does not use later lateral velocity, panel rank or outcomes to make the decision.

Compiled tree predictions matched all training predictions and all earlier TT682 development scores to 1e−12. The separate TT571 records are historical development games. No movement was changed, no new court runs were made and no qualification start was consumed.

[Protocol](protocol.json) · [Fitted thresholds](fit.json) · [Development](practice.json) · [Transfer](transfer.json) · [Implementation](../../scripts/experimental/tt683_warning_transfer.py)

```bash
python -m scripts.experimental.tt683_warning_transfer practice
python -m scripts.experimental.tt683_warning_transfer transfer
```
