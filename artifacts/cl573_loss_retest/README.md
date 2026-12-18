# CL573 · One-shot averaging under combined changes

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/loss_retest.py) · [Verifier](../../scripts/continual/loss_retest_score.py) · [Evidence](results.json) · [Tests](../../tests/test_passive_loss.py)

Replicate the CL572 simple control on four new simulated drops. Changed release, damping, mount roll, mass, drag, delay and other physical settings in [condition](../../scripts/continual/loss_retest.py). No prior bounce practice. Each first collision exactly matched the stationary event. Inverse learning continued for all active roles except frozen. The public estimate arrived at tick 24. Averaging first changed a command at ticks 28, 26, 30 and 26.

| Flights in six seconds | High .69 | High 1.53 | Shifted .69 | Shifted 1.53 | Total |
|---|---:|---:|---:|---:|---:|
| Average | 5 | 14* | 10 | 7 | 36 |
| Table response, inverse updates | 5 | 9 | 11 | 13* | 38 |
| Reversed half change | 4 | 5 | 11 | 5 | 25 |
| Both frozen | 5 | 8 | 11 | 9 | 33 |
| Aligned stationary | 2 | 2 | 2 | 3 | 9 |

Asterisks mark right censoring at six seconds. All remaining trials ended in a drop or rim/underside failure. Averaging lost seven flights against unchanged without its best release. Under the same higher damping, one setup gained five and survived to the limit while the other lost six and dropped at 2.72 s. The rig labels also index physical changes, so the contrast cannot identify camera dependence. The first measured ratio was lower on the losing high-damping setup (.770 vs .796).

Reject averaging. Unchanged with inverse updates gained five over frozen across these four, four of them from one release. CL560 went the other way. No replicated online advantage. The CL572 assistance and simulation limits still apply. A passive response alone cannot establish the consequences of an active movement.

Use CL524 settings and run `python -m scripts.continual.native_batch loss_retest 0 1 2 3` then `python -m scripts.continual.loss_retest_score`. Recorded CPU seconds including verification were 394.74.
