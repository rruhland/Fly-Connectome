# CL439 · An earlier point on the incoming arc gave no net gain

[Plan](PROTOCOL.md) · [Readout](../../scripts/continual/intercept.py) · [Trials](../../scripts/continual/intercept_trials.py) · [Scoring](../../scripts/continual/intercept_score.py) · [Results](results.json)

On 14 of 81 A and 12 of 55 B cases, a low descending forecast triggered retrieval from the earlier state, including the changed remaining time. Native simulation rechecked original outcomes and new actions on those cases. All other CL420 commands were identical, so reuse those measured outcomes. The earlier point is a query to a library trained at a common plane. The motor has no explicit key for longitudinal position.

| Intervention | Contacts | Legal A / B | Stable A / B |
|---|---:|---:|---:|
| Original | 121 | 55 / 41 | 49 / 33 |
| Two ticks earlier | 118 | 55 / 41 | 48 / 33 |
| Time only | 119 | 55 / 41 | 48 / 33 |
| Ball features only | 119 | 55 / 40 | 49 / 33 |
| Four ticks earlier | 116 | 56 / 40 | 49 / 32 |
| Best in hindsight | 121 | 56 / 43 | 50 / 35 |

**Stop.** The intervention saved one and lost one. Even with knowledge of the outcomes, only three original losses had a stable rescue. Stability includes both 1 mm height shifts. No new games, no online or median claim. The next table intervention needs different movement support, especially a way to bring the paddle farther into the table.

With CL161 settings run `python -m scripts.continual.native_batch intercept_trials 0 1 2 3` then `python -m scripts.continual.intercept_score`. Primary, 52.24 worker CPU seconds and 168 native branches.
