# Predict contact before correcting the joint commands

**The predicted strike improved placement but did not beat a simpler controller on legal returns.** Stop the anticipated-contact head. No live games or fresh starts.

| TT571 historical arrivals, 178 | Legal | Gains | Losses | Deep and central |
|---|---:|---:|---:|---:|
| TT655 | 159 | 0 | 0 | 108 |
| Raw optical and body inputs | 162 | 6 | 3 | 115 |
| Strike from linear motion | 159 | 3 | 3 | 124 |
| Strike from nonlinear motion | 161 | 5 | 3 | 125 |
| Random reward signs | 158 | 4 | 5 | 105 |

TT680 and TT666 provided 2,920 matched opposite movement pairs on 365 earlier arrivals from separate parents. Reuse the estimated outcomes, giving each legal return a bonus of up to 0.3 for placement. Fit a ridge model of the difference between the two rewards given the motor change and the observations. Read off the preferred change in the 12 leading motor directions. One bounded joint drive correction is issued, with measured feedback each tick.

For the strike inputs, project the proposed TT655 stroke through the learned TT691 motor responses and the TT395 visual paddle map. Compute where a short gravity projection of the observed flight crosses that face, how fast the gap closes and a rough outgoing velocity. This approximation neglects bounce and spin. The deployment computation uses only the current proposal, public body readings and optical estimate. The nominal evaluator grades the final commands separately.

Deep and central means modeled postbounce depth minus absolute lateral offset reaches 1 m. This is a proxy for the chance of getting a playable reply. Repeated historical development and isolated nominal scoring cannot establish that a longer rally would result. Fitting and loading examples took 2.24 CPU seconds, batch prediction for all methods 0.031 seconds, grading 11.10 seconds excluding initialization.

[Protocol](protocol.json) · [Results](summary.json) · [Policy](policy.npz) · [Implementation](../../scripts/experimental/tt697_anticipated_contact.py)

```bash
python -m scripts.experimental.tt697_anticipated_contact design
python -m scripts.experimental.tt697_anticipated_contact run
```
