# CL572 · How much of a surprising rebound to remember

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/loss_context.py) · [Verifier](../../scripts/continual/loss_context_score.py) · [Evidence](results.json) · [Tests](../../tests/test_passive_loss.py)

At tick 24 use the public CL570 ratio to update the learned interaction once. Interpolate from table toward the observation by the posterior probability of an alternative regime. Assume equal prior odds, a Gaussian table model scaled by 1.4826 times the table median absolute deviation and a uniform alternative on [.45,1]. Convert the revised ratio e to a speed contribution of (1−e)/(1+e). All active roles continue updating the joint inverse after an identical passive start.

| Flights | High .55 | Shifted .55 | High 1.65 | Shifted 1.65 | Total |
|---|---:|---:|---:|---:|---:|
| Surprise weighting | 7 | 6 | 7 | 5 | 25 |
| Fixed table interaction | 7 | 6 | 6 | 4 | 23 |
| Simple average | 6 | 6 | 9 | 8 | 29 |
| Reversed surprise | 6 | 6 | 3 | 4 | 19 |
| Aligned stationary CL570 | 2 | 2 | 3 | 2 | 9 |

The two extra flights under higher damping both came with **shorter** survival than unchanged. All active runs failed before six seconds. Surprise weighting lost to simple averaging on both rigs. Stop it and test the simpler control on separate starts. The mask, starting posture, optical mount estimate, crossing forecast and designed speed maintenance remain. The drop supplies no commanded landing or height. Simulation only.

Use CL524 settings and run `python -m scripts.continual.native_batch loss_context 0 3 4 7` then `python -m scripts.continual.loss_context_score`. Recorded CPU seconds including verification were 303.63.
