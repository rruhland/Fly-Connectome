# CL563 · The table prior helps most on the first few movements

[Protocol](PROTOCOL.md) · [Model](../../scripts/continual/exchange_lag.py) · [Scoring](../../scripts/continual/exchange_lag_score.py) · [Evidence](results.json) · [Active test](../cl564_quick_response/README.md)

Predict the difference between the next available encoder and the reference actually sent. Each change in reference can affect the next three exchanges. Start from the CL528 table filter. Fit the residual online by ridge regression with three coefficients shared between axes and three more per axis. Penalize the latter four times as strongly. No camera or rig label enters the prediction. Every predicted reading precedes its use as supervision. Every release starts independently. The comparison with zero removes this forward model's table prior only.

| Mean absolute error, encoder counts | First five movements | Later movements | Moving | Idle |
|---|---:|---:|---:|---:|
| Perfect tracking assumption | 1.255 | .935 | .950 | .191 |
| Previous error | .760 | .671 | .673 | .598 |
| Table filter | .776 | .584 | .593 | .308 |
| Table plus last residual | .534 | .488 | .489 | .466 |
| CL528 scalar delay fit | .552 | .365 | .374 | .330 |
| Shared residual from table | .494 | .328 | .336 | .233 |
| Shared residual from zero | .610 | .319 | .333 | .226 |

The model passed the prediction screen on eight recorded CL555 static and CL560 online histories. Equal weighting per trajectory and across axes. Moving error .336 on each rig. The initial advantage over zero reversed slightly later. The tracking assumption is best on idle steps. The first five changed writes matter because these short drops can end before the old inverse makes one different command. The active check below rejects using the new predictor as a simple compensator.

Run `python -m scripts.continual.exchange_lag_score` with the CL413 archive and CL555 and CL560 tapes. Primary, .64 CPU seconds.
