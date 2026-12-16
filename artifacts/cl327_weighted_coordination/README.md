# CL327 · Weighting updates preserved existing wins but tied the pooled score

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/weighted_coordination.py) · [Reissue](../../scripts/continual/weighted_coordination_trials.py) · [Results](results.json)

Use CL326 evidence before each new shot to blend the original and learned command maps. Continue to update on every movement even when the learned map gets little influence. Run each alternative from its own encoder history. Same 40 archived cues under three action interfaces as CL324. No live games or hidden switches here.

| Earlier evidence | Unchanged legal / stable | Positive legal / stable | Negative legal / stable | Total legal |
|---|---|---|---|---|
| Accumulated | 28 / 27 | 18 / 13 | 21 / 17 | 67 |
| Automatic application | 25 / 24 | 18 / 15 | 24 / 17 | 67 |
| Latest only | 30 / 26 | 16 / 10 | 21 / 18 | 67 |
| Constant half | 30 / 25 | 10 / 8 | 16 / 15 | 56 |
| Reversed | 27 / 24 | 5 / 2 | 12 / 7 | 44 |
| Frozen | 29 / 28 | 4 / 1 | 10 / 9 | 43 |
| First only | 29 / 26 | 10 / 8 | 10 / 8 | 49 |
| Supplied correct map | 29 / 28 | 29 / 28 | 29 / 28 | 87 |

The CL324 criterion passed. Accumulated evidence displaced one unchanged win, saved 14 positive and 12 negative wins and displaced one negative win. Both changes improved across all three groups. After five previous experiences it earned 15/25 and 17/25 versus 6/25 and 5/25 first-only. The CL327 superiority criterion failed. All three ways of applying learned memory at the top tied overall. Keep the accumulated method as a development candidate for the explicit retention objective. Stop weight variations. Test the stronger claim on other starts with active play and actual switches.

The verifier reconstructed all commands and all eight shared controls matched the previous study on commands, estimates, encoders, contacts, awards and stability checks. The 120 primary updates took 3.86 ms median and 22.41 ms p99. Four exceeded 16.67 ms. Worker CPU 96.41 s for 2,436 branches. With CL161 settings run `python -m scripts.continual.native_batch weighted_coordination_trials 0 1 2` then `python -m scripts.continual.weighted_coordination_trials`.
