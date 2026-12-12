# Learn an arm response from differences between earlier attempts

The measured arm model reduced five-control RMS joint prediction error on separate games from 41.65 mrad for constant position difference to **28.98 mrad**. The earlier TT545 body model gave 37.08 mrad. Advance to the [same-ball feedback test](../tt654_track_donor/README.md).

Each of 63 earlier TT573 arrivals has an ordinary stroke and twelve variations from the same initial condition. We excluded the TT652 releases. Fit a regularized linear model of the difference in the next joint increment given differences in encoder angles, backward increments, reference tracking errors and achieved reference change. This used 10,004 transitions across 564 paired trajectories from 47 releases. The 16 held releases gave 192 trajectory pairs and 2,610 overlapping five-control windows. Only the starting state and intervening command increments enter each prediction. Both paid and unsuccessful attempts provide data.

A discrete linear quadratic regulator converts the learned response to a fixed matrix offline. A live correction uses that matrix times the latest deviation from the desired body history. No search, backpropagation, ball model or hidden observations enter the command. This experiment evaluates arm prediction only. Reading trajectories, fitting and verification took 2.8 CPU seconds.

[Protocol](protocol.json) · [Weights and results](model.json) · [Training](../../scripts/experimental/tt653_body_feedback.py)

```bash
python -m scripts.experimental.tt653_body_feedback fit
```
