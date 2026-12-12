# A failed correction can teach the wrong lesson

Assume separate unknown tolerances for radial offset and outgoing flight range. Predict the chance of success from both hazards under the original action and the nominal effects of moving the blade by 12 mm or shortening the shot by 30 cm. Charge a six percentage point cost for a change. Update a joint probability grid only from the selected movement's award. Use the recorded order and TT771 nominal grades.

| Online decision rule | Closing / 152 | Later / 144 |
|---|---:|---:|
| Original | 134 | 126 |
| TT758 wide | 136 | 128 |
| Simple radial and range limits | 138 | 134 |
| Prior grid only | 139 | 133 |
| Reset each game | 139 | 134 |
| Carry | 135 | 131 |
| Carry positive only | 133 | 128 |
| Carry negative only | 136 | 123 |

Stop. The carried radial tolerance fell from 80 to 70 mm. In the first block the learner used centering 75 times, up from 41 with the prior. The 12 gains across both responses cost 11 losses. A fault after taking the corrective action can be interpreted as excessive error even after the assumed repair. The model cannot infer that the repair itself was harmful. These are historical model outcomes on the triggered subset only.

[Protocol](protocol.json) · [Traces](summary.json) · [Code](../../scripts/experimental/tt772_competing_risk.py). Scoring took 0.11 CPU seconds. Run `python -m scripts.experimental.tt772_competing_risk run`.
