# CL1438 · Recover lift from the most recent observed flight

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/renew_lift.py) · [Weights](fit.json) · [Branch test](../../scripts/continual/renew_lift_score.py) · [Results](results.json) · [Tests](../../tests/test_renew_lift.py)

**Refreshing the old learned readout earned seven new triples across the two surface conditions. A newly trained readout earned three.** All three policies kept every previous powered hit in the fixed observation test. Take the stronger, simpler reuse result into [full feedback](../cl1442_renew_motion/README.md). Longer late travel and displacement at expiry are concerns.

| Prior movement history | Readout | Hits | Pairs | Triples | Squared step change | Late travel | Final displacement |
|---|---|---:|---:|---:|---:|---:|---:|
| [CL1434](../cl1434_lively_surface/README.md) | Original | 33 | 13 | 0 | 15.77 | 69.67 | 9.27 |
| Same | Reuse | 39 | 13 | 6 | 17.35 | 85.44 | 14.25 |
| Same | New fit | 36 | 13 | 3 | 16.14 | 73.98 | 16.54 |
| [CL1420](../cl1420_as_placed/README.md) | Original | 24 | 7 | 0 | 14.79 | 39.66 | 18.28 |
| Same | Reuse | 25 | 7 | 1 | 14.86 | 36.34 | 25.57 |
| Same | New fit | 24 | 7 | 0 | 14.16 | 33.32 | 25.05 |

Each panel uses the same 32 releases under different physics. Score consecutive powered strikes from contact two, upward speed >50 mm/s and rise ≥45 mm. No run exceeded three. The single gain on the lower coefficients vanished at a 50 mm threshold. Costs are means over starts and pitch joints, in encoder counts for travel after eight intervals and final absolute displacement from activation, squared counts for changes of step. The score includes a frozen branch of later camera inputs, other joint actions, original power expiry and the starting arm profile for that drop. The independent sliding solver matched all unchanged contacts.

## Readout

At the first public second revision whose estimated third arrival is due, take over pitch from [CL1399](../cl1399_next_flight/README.md). Future estimates give time remaining directly. For a crossing due now or in the past, add one flight estimated from current optical speed at equal contact height, limited to 3–12 exchanges. A fresh measured flight can renew this process. Without new evidence this interval runs out. The original opening does not recur. Reuse conditions the existing follow-through on this remaining time. Each decision is a new bounded pitch increment using current references, the prior increment and the learned arm response.

The separate 24-weight readout uses seven temporal features scaled to the predicted flight duration, interactions with flight duration and response, common and differential joint displacements and previous increments. Practice used 64 earlier launches with randomized rebound, shoulder response and length. It included failed powered hits where the ball came back. A noisy teacher supplied the third arrival and flight duration during practice. A derivative-free search on 278 practice histories selected weights on another 128 randomizations of the earlier starts. These repeated examples increased training-validation triples from 13 to 19, with no further powered return. This model has no gate for current camera quality. At test, only public estimates supply timing. Neither model plans in play or changes any absolute limits.

Use the shared [CL1439 extraction](../cl1439_spin_ambiguity/README.md) for the two pinned histories. Run `python -m scripts.continual.renew_lift` and `python -m scripts.continual.renew_lift_score`. CPU 30.37 s for practice, .58 s for scoring, excluding builds and shared extraction.
