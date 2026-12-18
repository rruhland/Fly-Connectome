# CL536 · Opposite-side movements can rescue a complete miss

[Plan](PROTOCOL.md) · [Movement](../../scripts/continual/mirror_memory.py) · [Scorer](../../scripts/continual/mirror_memory_score.py) · [Native results](results.json)

At each [CL486](../cl486_live_revision/README.md) development decision, rebuild the rolling player's cue and four-tick update. Reflect the public x, lateral velocity and direction request together with pan and wrist roll rates. Also test storing the setpoint motion a command can produce given position limits. The effective bank uses the current public starting reference for all examples. It changed 2,415 of 16,100 scalar commands at each start. This measures the effects of joint limits on setpoints, not actual encoder displacement. For each bank, run all three directional queries against the identical incoming shot. Every original query reproduced the prior actions and native outcome.

| Any direction within each bank, in hindsight | Legal | Stable | Former faults rescued stably |
|---|---:|---:|---:|
| Rolling, actual direction only | 69 | 64 | 0 |
| Original | 74 | 69 | 2 |
| Reflected | 70 | 65 | 3 |
| Both | 77 | 67 | 3 |
| Original effective | 68 | 59 | 2 |
| Both effective | 71 | 62 | 4 |
| Any of the 15 alternatives | 83 | 73 | 5 |

Stability requires success at nominal and both ±1 mm shifts. One stable rescue was on an opening, four in rally play. On the 13 [unreadable departures](../cl532_optic_departure/README.md) the union reached four legal and three stable. Both effective solved the complete miss on 4491 leg three for two directions. No other complete miss had a stable solution. The experiment cleared the additional support criterion with three rescues beyond the original directions, but fell short of six overall. **Stop this movement set.** The upper bound includes different actions for each launch, selected after the result.

One possible next step had been to use [SquareCB](https://github.com/VowpalWabbit/vowpal_wabbit/blob/master/vowpalwabbit/core/src/reductions/cb/cb_explore_adf_squarecb.cc#L119-L193) or [RegCB](https://github.com/VowpalWabbit/vowpal_wabbit/blob/master/vowpalwabbit/core/src/reductions/cb/cb_explore_adf_regcb.cc#L90-L125) on the new alternatives. The former explores based on predicted cost gaps and the latter can eliminate choices by confidence intervals. Neither can overcome failure of every action on a given input. Skip that work given this coverage.

Use CL510 settings. Run `python -m scripts.continual.native_batch mirror_memory 0 1 2 3` and `python -m scripts.continual.mirror_memory_score`. Primary, 3,395 native branches in 112.83 worker CPU seconds, 57.92 seconds elapsed.
