# CL1430 · Can agreement on how a joint moves tell us which memories to use?

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/transfer_likelihood.py) · [Replay](../../scripts/continual/transfer_likelihood_score.py) · [Results](results.json) · [Tests](../../tests/test_transfer_likelihood.py)

**Better bounce forecasts came with worse table forecasts in every history.** Reject this replacement for the controller. The simpler comparison using only the commands to select past movements improved on pooling on average in all three revisits, though the stronger [CL1354](../cl1354_infer_body/README.md) predictor merits a direct comparison on these new bounce histories.

| Revisit | Response evidence | Command evidence | Pool | Reset | Given source |
|---|---:|---:|---:|---:|---:|
| Table | .08413 | .06996 | .07341 | .08575 | .07318 |
| Simulated bounce | .04610 | .05703 | .05959 | .05334 | .04058 |
| Recorded arm | .10787 | .11222 | .11919 | .11027 | .09910 |

Values are mean absolute error in degrees of next measured pitch increment, weighted by transitions within a history and then averaged equally across four histories. Each uses three public [CL930](../cl930_pace_games/README.md) table openings of up to 120 readings, four active drops from one [CL1420](../cl1420_as_placed/README.md) setup and ten Desk 65 recorded activations. Repeat with the next three table openings, four drops and last eight activations. The same eighteen physical recordings recur in all four histories. The first movement back on Desk 65, activation 51, averaged .11515 vs .12975 pooled. Across the first five transitions of each physical revisit, response averaged .13376 vs .15002 pooled. Detection of reversals was weak. Averaged over exposures, the response rule found six of the 26 abrupt turns with ten false calls.

## What the agent sees

Each movement begins from separately zeroed command and position, with a known boundary. Three independent linear models predict pitch increments from reference changes now and previously, tracking error, and the two most recent encoder increments. Learn only on completed transitions, using the preceding request. The regularizer is .25. Keep sufficient statistics for up to 64 prior movements. No labels, timestamps, scores, privileged state or backpropagation. Only the final assisted comparison knows the source.

For each past movement independently, compare shared and separate Gaussian regressions with unknown variance, two prior degrees of freedom at one encoder count, and equal prior odds. Use the probability of sharing as a fractional weight in the pooled regression. The command comparison uses the same calculation on successive changes in issued references. Both modes forecast actual joint motion. By movement end, response evidence weighted past movements from the current source at .39 on table, 1.00 in simulation and .90 on the real recordings. Other sources averaged .003, .030 and .050 respectively. Rejecting so many earlier table samples hurt retention. These weights also reflect how the controller moves and which observations are available.

## Robustness and limits

Reversing the order of the bounce sources preserved the direction of all three response versus pool differences. Thinning table records to every other observation did too. This sensitivity check hides intervening 60 Hz commands while lengthening the target window. Five transitions span about 83 vs 167 ms. The thinning cannot isolate cadence. Do not compare absolute errors across rates. No claim about the effect of a different command on play.

Run `python -m scripts.continual.transfer_likelihood_score` with public commit aa3cc1be available. CPU 13.55 s.
