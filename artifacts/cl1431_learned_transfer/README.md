# CL1431 · Can the learner predict which earlier movements will help?

[Protocol](PROTOCOL.md) · [Memory](../../scripts/continual/learned_transfer.py) · [Replay](../../scripts/continual/learned_transfer_score.py) · [Results](results.json) · [Tests](../../tests/test_transfer_likelihood.py)

**Learning from earlier forecast errors narrowed the table deficit without closing it.** Against pooling, recorded and simulated bounce improved in four of four histories and table improved in one. All four orders and sampling conditions still averaged worse on table. The predeclared screen failed.

| Revisit, next-step MAE in degrees | Learned | Frozen within each movement | Omit paired evidence | Response rule | Pool |
|---|---:|---:|---:|---:|---:|
| Table | .07437 | .07765 | .07964 | .08413 | .07341 |
| Simulated bounce | .04790 | .04807 | .04574 | .04610 | .05959 |
| Recorded arm | .10394 | .10397 | .10342 | .10787 | .11919 |

On Desk 65, the first five transitions per movement improved to .10522 vs .15002 pooled. The first entire movement back averaged .11219 vs .12975 pooled. This is activation 51 under four different earlier histories. The learner was less likely to predict a sharp change in direction. Across four exposures to the same 26 recorded turns it identified 17 of 104 vs 20 pooled and made 27 false calls vs 41. Removing the evidence inputs gave even lower overall error on both bounce tasks. End-to-end motion and damping remain untested.

## What is learned

Keep the [CL1430 observations, regression and four history splits](../cl1430_motor_evidence/README.md). Pair each previous movement separately with the current one. At every step predict the next encoder increment with and without that previous movement. At the next reading, use the reduction in absolute error divided by the sum of both errors plus one encoder count as the signed target. Average contributions to the regression over the archive so a larger archive gets no extra training weight. Never carry an unfinished transition between movements.

A 24-feature ridge regression learns expected gains from current and initial requests, opening alignment, lengths, the two CL1430 evidence scores and their interactions. Weight a prior movement by .5 + 5 times predicted gain clipped to [0,1]. Each forecast fits one regression under all these weights. The target measures the value of adding a single record to the local fit. Marginal gains can differ when many memories are mixed. The [matched weight control](../cl1437_matched_transfer/README.md) checks whether merely changing the total strength of prior experience explains the difference.

The frozen comparison holds only the gain coefficients fixed during a movement. The response model and pair features still update. All five CL1430 controls reproduced within 10⁻¹² on every motion's error and reversal summaries. In the JSON, `wins` remains CL1430 response versus pool and `opening_wins_vs_pool` compares the learned rule with pooling on the first entire motion. The 30 Hz sensitivity retains the omitted intermediate command problem. This is development replay on fixed actions. No controller change.

Run `python -m scripts.continual.learned_transfer_score` after CL1430. CPU 22.98 s.
