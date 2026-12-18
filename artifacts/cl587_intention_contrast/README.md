# CL587 · Does requested direction separate from movement?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/intention_contrast.py) · [Verifier](../../scripts/continual/intention_contrast_score.py) · [Evidence](results.json) · [Tests](../../tests/test_return_pace.py)

Estimate a signed effect of requested direction within each of 70 practice arrivals. Adjust the movement to the requested direction before combining across arrivals. Use the same 1,120 examples for dense recall, and shuffle the effects across states for a specificity control. Reissue each movement from the stored cue including its optical revision.

| Movement | CL488 legal / stable | CL523 legal / stable | Correct side of 87 requests |
|---|---:|---:|---:|
| Rolling | 98 / 85 | 42 / 40 | 57 |
| Paired | 94 / 82 | 44 / 41 | 53 |
| Dense | 97 / 84 | 45 / 37 | 58 |
| Shuffled | 94 / 79 | 42 / 41 | 50 |

Paired saved one and lost five on CL488. On CL523 it saved two including opening 8642 and lost none. No opening was displaced. The change fails the preregistered cross-roster and dense comparison. Stop before live promotion.

Exploratory coverage from the per-row legal flags gives an upper bound on choosing among these four movements on the same cue. Only seven of the first 24 baseline failures and five of the second 24 have any winning alternative. Twenty baseline failures missed contact and 28 hit without a legal return. All five immediate losses made contact. Only 8642 had a winning alternative among these readouts. Seek a broader acquired response to contact errors before improving selection. No streak or online improvement is inferred.

Primary implemented and verified this study. CPU seconds reported by the study were 84.56.

Use CL524 settings. Run `python -m scripts.continual.native_batch intention_contrast 0 1 2 3`, then `python -m scripts.continual.intention_contrast_score`.
