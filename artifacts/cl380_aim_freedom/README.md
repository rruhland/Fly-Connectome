# CL380 · Relaxing lateral placement did not rescue a single failure stably

[Protocol](PROTOCOL.md) · [Direct goals](../../scripts/continual/aim_freedom.py) · [Audit](../../scripts/continual/aim_freedom_score.py) · [Results](results.json)

The aim is to maintain a rally. Measure the cost of the secondary half-table objective by giving the same center player different lateral goals on 70 matched development inputs. The original and center commands and outcomes reproduce CL347 exactly. Drift continues incoming lateral speed for the requested .65 s flight, clipped to ±.48 m.

| Lateral request (m) | Legal A / B | Stable | Saved / displaced | Original half |
|---|---:|---:|---:|---:|
| Alternating ±.32 | 20 / 25 | 38 | 0 / 0 | 38 |
| −.48 | 20 / 24 | 33 | 2 / 3 | 23 |
| −.32 | 20 / 26 | 39 | 1 / 0 | 21 |
| −.16 | 19 / 26 | 38 | 1 / 1 | 24 |
| 0 | 20 / 25 | 36 | 2 / 2 | 24 |
| .16 | 19 / 26 | 38 | 1 / 1 | 17 |
| .32 | 19 / 25 | 37 | 0 / 1 | 20 |
| .48 | 20 / 25 | 32 | 2 / 2 | 22 |
| Drift | 21 / 25 | 37 | 1 / 0 | 28 |

None of the 25 center losses were legal at nominal and both ±1 mm shifts for any alternative. Skip learning a lateral preference on this action family. Every input here originally came from another player with frozen memory. The outcomes are conditional on that history.

Under CL161 settings run `python -m scripts.continual.native_batch aim_freedom 0 1 2 3` then `python -m scripts.continual.aim_freedom_score`. 1,327 native branches took 84.89 worker CPU seconds and 36.19 s elapsed.
