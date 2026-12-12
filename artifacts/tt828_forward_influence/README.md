# Can actuator limits explain the lost wins on landing corrections?

A fresh Astra review found more saturated joint commands early in TT818's four spoiled wins than its eleven rescues. The player predicts encoder motion with nonlinear dynamics and clips both rates and reference positions. Its existing impulse matrix assumes fixed linear dynamics with no saturation. Test whether computing forward sensitivity along the single predicted stroke improves predictions of commanded motion. All model weights and controller parameters stay fixed. No backpropagation.

Compare the difference between the first five original command rows and the corresponding rows under both TT818 directions and the TT819 half-size change. Use final command clipping in every arm. These are issued motor responses with feedback. No alternative action is generated for deployment.

| Forward sensitivity | RMS error on 51 later receipts | On 13 original faults |
|---|---:|---:|
| Fixed impulse | .05615 | .06112 |
| Linear with clipping | .05020 | .05528 |
| Nonlinear with clipping | .05619 | .06082 |

**Stop.** Local sensitivity failed the required 20% improvement, and clipping alone in a linear model did better. Finite treatments can cross clipping boundaries. No native intervention. Computation took 1.55 CPU seconds plus setup.

[Protocol](protocol.json) · [Scores](summary.json) · [Code](../../scripts/experimental/tt828_forward_influence.py). Run `python -m scripts.experimental.tt828_forward_influence run`.
