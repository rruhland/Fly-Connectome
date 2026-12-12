# Reconstructing the timing learner from zero

[Protocol](protocol.json) · [Predictions](summary.json) · [Action check](../tt933_label_actions/README.md) · [Source](../../scripts/experimental/tt932_learning_history.py)

Every initial and final timing matrix, right-hand side and count in the following sequence matched the saved state. The first two TT806 blocks were separate comparisons. An initial [lineage check](first-protocol.json) stopped when it encountered that discontinuity. The final sequence is TT775 carry, TT783 transfer, TT806 on TT786, TT811, TT856, TT859, TT861, TT872, TT892 and the first 24 TT905 games. At the start of TT905 there were 196 failures, 7,237 legal returns and 253 left selection examples.

Use the **same actual TT905 carry histories** for every calculation. Predict before the next outcome. Measure absolute timing error in controls on 1,529 approaches. Count changes to the ordinary, slow or left specialist choice, with the left choice taking precedence over timing. Filter both earlier and subsequent updates for each label ablation.

| Update policy | Mean error | Movement changes | Specialist selected | Slow selected |
|---|---:|---:|---:|---:|
| Continue learning | 0.10739 | 0 | 0 | 27 |
| Freeze at TT892 | 0.10746 | 0 | 0 | 27 |
| Start empty | 0.11251 | 3 | 2 | 26 |
| Only wins | 0.10753 | 2 | 0 | 25 |
| Only faults | 0.10933 | 39 | 39 | 25 |
| Equal timing weight | 0.10743 | 2 | 0 | 25 |

Small differences can change an action when the estimated time is close to the 14-control boundary. The empty memory on these histories evolves differently from the live cold player, whose earlier different actions alter the rest of its experience. The [action attribution](../tt933_label_actions/README.md) keeps those comparisons separate. This audit uses the first half only and makes no changes to qualification.

Run `python -m scripts.experimental.tt932_learning_history run`.
