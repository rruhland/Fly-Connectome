# CL1773 · Remembering the last flight can send the arm the wrong way

**Reject this memory rule and both learned changes.** On 88 later films, starting with the previous flight class cost seven lifts compared with waiting for the current one. The recorded class changed in 46 of 56 comparable transitions. Giving the learner the future optical class immediately still failed to beat the original.

[Plan](PROTOCOL.md) · [Code](../../scripts/continual/rebound_memory.py) · [Fit](fit.json) · [Evaluation](../../scripts/continual/rebound_memory_score.py) · [Results](results.json.gz) · [Tests](../../tests/test_rebound_memory.py) · [Hashes](files.sha256)

Separate the first revised optical ratio at .71. Fit one rate law on 34 observed short returns and one on 35 long ones in the first 72 original histories. Three offered no revision. Each law adds a six-window function of the current forecast, three joint rates and terms for estimated response and last rate. Use 18 rounds of paired random perturbations with seven elites, scoring depth, both heights, timing, earlier losses and motion cost. Short practice earned 34 vs 33. Long practice fell 58 → 57 despite objective improvement. Do not identify a true material coefficient from a ratio.

All comparisons keep the CL1750-conditioned arm estimate learning throughout the current motion. Prior uses the unmodified rates. Late adds the new law once the ratio arrives. Recall uses the last available public class until the current revision, then switches to the new one. Clear at every new setup. Opposite deliberately inverts that early evidence. Short and long start with one fixed choice then use the current revision. Oracle uses the upcoming public classification before it is observed for diagnosis. Every player reissues the arm on fixed images. No feedback from changed actions to later visual lessons.

| Controller | Lifts 45 / 50 mm | Minima | Lost openings | Reached 2 / 3 | Pitch turns issued / measured |
|---|---:|---:|---:|---:|---:|
| Prior | 107 / 99 | 91 / 90 | 0 | 28 / 5 | 64 / 62 |
| Late | 100 / 94 | 85 / 83 | 3 | 24 / 3 | 26 / 32 |
| Recall | 93 / 85 | 78 / 76 | 4 | 19 / 2 | 24 / 35 |
| Opposite | 96 / 93 | 83 / 72 | 3 | 20 / 3 | 15 / 26 |
| Short | 80 / 77 | 75 / 71 | 7 | 12 / 0 | 12 / 23 |
| Long | 99 / 93 | 82 / 81 | 4 | 24 / 4 | 26 / 31 |
| Oracle | 100 / 96 | 86 / 82 | 3 | 24 / 3 | 26 / 33 |

Use [CL1772 scoring](../cl1772_landing_gain/README.md). On 10 repeats recall earned 13 vs late 13, opposite 9 and original 15. On switches it earned 48 vs late 55, opposite 55 and original 59. On 28 first offers it earned 30 vs 31 original. The reduced turn count came with lost play. Peak observed pitch travel after expiry went from 3.89° to 3.94°. The roster is deliberately variable, so these results say little about persistence on a single real ball. Even an ideal label could not overcome the loss in how this learned movement used it. Stop before camera pilots. Practice 34.54 CPU seconds, replay 7.40.

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with this study’s generated outputs absent. Keep prior artifacts.

```sh
.venv/bin/python -m scripts.continual.rebound_memory
.venv/bin/python -m scripts.continual.rebound_memory_score
.venv/bin/python -m pytest -q tests/test_rebound_memory.py
```
