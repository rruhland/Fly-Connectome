# CL548 · The value of a table memory depended on its partner

[Protocol](PROTOCOL.md) · [Motor combinations](../../scripts/continual/component_exchange.py) · [Verifier](../../scripts/continual/component_exchange_score.py) · [Evidence](results.json) · [Conditions](../cl545_recent_table/README.md)

On all four CL545 first drops the older CL542 memory had beaten the one acquired during CL540. Keep the simulated environment, camera timing and active updates unchanged. Cross the two initial joint inverses with the two initial racket responses. Every trial starts from table experience only. The response is a pair of gains for normal effort and lateral steering. The joint inverse translates the resulting request into joint rates.

| Inverse | Racket response | A lower | A upper | B lower | B upper | Total |
|---|---|---:|---:|---:|---:|---:|
| Earlier | Earlier | 17 | 18 | 11 | 8 | 54 |
| Earlier | Recent | 18 | 4 | 10 | 13 | 45 |
| Recent | Earlier | 7 | 9 | 5 | 7 | 28 |
| Recent | Recent | 11 | 12 | 9 | 7 | 39 |

**No component passed the independent preference test.** With the earlier response, replacing the recent inverse by the earlier one gained 26 flights, positive on every release. With the recent response, the same change gained six overall but lost one on rig A and lost one overall after removing the best pair. With the recent inverse, replacing the recent response by the earlier one lost 11 flights. With the earlier inverse, that same swap gained nine, all dependent on one gain of 14. The interaction in pooled scores was 20 flights, with 17 from A upper alone. These are four development cases with nonlinear contacts and a time cap. This does not establish robust incompatibility.

Treat the inverse and response as a coupled choice until a later experiment establishes when they can be composed separately. The data are consistent with a large sensitivity to a few discrete writes. More training data, different demonstrations and changes in the fit are confounded. The arm has no demonstrated ability to identify the best pair itself.

Under CL545 settings run `python -m scripts.continual.native_batch component_exchange 0 1 2 3` and `python -m scripts.continual.component_exchange_score`. Reissued all 16 trajectories and verified shared sensory prefixes through the first differing write. Primary, 202.27 worker CPU seconds and 112.86 seconds elapsed for the eight additional native drops.
