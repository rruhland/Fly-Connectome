# CL1153 · The time scale of a movement changes what the arm learns

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/response_span.py) · [Results](results.json) · [Tests](../../tests/test_response_span.py)

Use the same commands to compare models of three pitch joints on [CL1148 blade](../cl1148_roll_grip/README.md), [CL1152 frozen](../cl1152_level_transfer/README.md) and the eight published Desk 65 R8 activations. Fit eight lag coefficients per joint by recursive least squares with a [table-derived prior](../cl952_body_recheck/README.md). Learn from the last encoder difference or from the difference over three exchanges and the sum of the corresponding input histories. Scale the latter by 1/√3 on both sides to account for overlapping intervals. Reconstructed every recorded one-step prediction in both simulated histories.

## Mean absolute error over three exchanges

| Commands | Moving windows | Metric | Fixed table | Frozen after setup | Updating | Three-exchange fit | Generic updating | Generic three-exchange |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| Blade | 1126 | Pitch ° | .585 | .579 | .258 | .249 | .255 | .254 |
| Blade | 1126 | Fore-aft mm | 1.265 | 1.014 | .650 | .631 | .647 | .642 |
| Frozen | 1128 | Pitch ° | .546 | .558 | .246 | .236 | .245 | .243 |
| Frozen | 1128 | Fore-aft mm | 1.289 | 1.012 | .625 | .602 | .623 | .616 |
| Recorded | 176 | Pitch ° | .584 | — | .380 | .370 | .372 | .378 |
| Recorded | 176 | Fore-aft mm | 1.398 | — | .994 | .903 | .896 | .898 |

On the first simulated offer of each blade history, pitch error dropped from .322 to .270° and fore-aft error from .788 to .695 mm. On recorded first-activation data the figures changed from .469 to .471° and 1.307 to 1.183 mm. Single-step pitch error on all recordings went from .173 to .179°. The generic updating prior narrowly beat the table fit on recorded fore-aft error. No calibration period is in those recordings. Reset the input history and carry parameters between activations. The frozen-after-setup slot duplicates fixed there.

On the 84 scored blade windows ending at the nearest read to contacts after the first, pitch error worsened from .239 to .245°. On the two runs shortened by motor learning, 114802 and 114825, the ordinary online model already predicted third-contact pitch changes on the updating histories within .126° and .022°. Frozen prediction on the same commands missed by .640° and 1.109°. Of the three gained pairs, updating improved third-contact pitch predictions over frozen on 114805 and 114823 but worsened 114831. A forecast error alone does not explain why the ball leaves.

The three-exchange estimator passes the screen for [CL1154](../cl1154_span_play/README.md). Predictions use parameters at the start of a window and the recorded commands over that window for analysis only. Windows overlap. Weight each simulated installation equally. Real windows pool the eight traces at their own cadence. Distances are local geometric projections from encoders, excluding flex. No new physical data, actions or deployment.

Run `python -m scripts.continual.response_span`. Requires the Desk 65 Git object. Python CPU 2.52 seconds.
