# Joint correction toward the range of earlier successes

[Plan](protocol.json) · [Scores](summary.json) · [Code](../../scripts/experimental/tt880_adaptive_envelope.py)

Track the 95th percentile of each TT879 margin after wins. On a fault, tighten the weakest dimension. At +10 apply a single bounded linear joint response to bring the expected departures and contact radius inside the current limits. Use a fixed prior or successful outcomes alone for comparison. The historical arm updates on its original outcomes. The rehearsal does not train on counterfactual feedback.

The 133 affected shots on TT865 had 122 actual wins and 11 actual faults. The model misclassified nine wins and two faults. That limits the value of aggregate gains.

| Method | Legal in rehearsal | Saved | Lost |
|---|---:|---:|---:|
| Original | 115 | – | – |
| Fixed | 121 | 6 | 0 |
| Successes only | 122 | 8 | 1 |
| Carry | 122 | 8 | 1 |
| Reverse | 108 | 3 | 10 |

Only three of the eight apparent carry rescues were real baseline faults. Carry tied successes alone and missed the four-rescue requirement. Stop this correction. Run `python -m scripts.experimental.tt880_adaptive_envelope run`. Cost 22.3 CPU seconds.
