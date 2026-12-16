# CL382 · Combining neighboring commands saved nine returns and displaced four

[Protocol](PROTOCOL.md) · [Retrieval](../../scripts/continual/motor_neighborhood.py) · [Audit](../../scripts/continual/motor_neighborhood_score.py) · [Scores](results.json.gz)

Use the five nearest successful demonstrations from distinct practice examples. Each recalls a target, contact time and rate adjusted for the same public arrival and assigned half. Compare individual continuous servo outputs, their coordinate median at each tick and the individual response nearest the median target parameters. Match the center commands and outcomes exactly on 70 opportunities.

| Choice | Legal A / B | Stable | Saved / displaced |
|---|---:|---:|---:|
| Original nearest | 20 / 25 | 38 | 0 / 0 |
| Second | 19 / 26 | 36 | 8 / 8 |
| Third | 21 / 21 | 32 | 4 / 7 |
| Fourth | 20 / 24 | 34 | 7 / 8 |
| Fifth | 16 / 24 | 30 | 5 / 10 |
| Per-cycle median | 23 / 27 | 43 | 9 / 4 |
| Representative | 19 / 27 | 38 | 4 / 3 |

The median gained four net on 32 openings and one on 38 continuations. It reached the requested half 47 times vs 38. It displaced one initial and three later successes, failing the maximum of two. No promotion. In hindsight, the five individual choices covered eight center faults stably, four per panel. These were all contacted faults. Of 64 practice source indices used, 55 recurred across different launches. This permits a separate test of useful feedback across inputs. The median helped on one shot where all five individual choices failed.

Run `python -m scripts.continual.native_batch motor_neighborhood 0 1 2 3` then `python -m scripts.continual.motor_neighborhood_score`. Successful jobs took 86.17 worker CPU seconds and 37.86 s elapsed for 952 branches. An initial run stopped because it compared the new baseline with the pre-CL347 motor. The completed run verifies the center motor in workers and scorer.
