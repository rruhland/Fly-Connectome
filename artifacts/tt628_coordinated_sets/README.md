# Several coordinated goals on the pupil's approach

**Advance to the held movement test.** At the public cue plus five control ticks the training teacher found at least one nominally legal option on 19/22 previously failed approaches. On 18 it found several. The teacher supplied 108 different options across those misses. We advanced because the training labels covered enough arrivals to test a shared fit.

Replay the same 59 historical TT553 approaches used in TT626 from their native camera and body history. The pupil issues the first five commands. At that point collect the candidate trajectories from a TT476 teacher query, before the uncertainty reranking. Retain legal candidates as sequences of fifteen actuator-limited desired references, removing duplicates within the set. A complete candidate was judged in the nominal training model. The pupil can still fail to execute it in play. Previously paid approaches also contribute a guaranteed example from the real pupil. No held labels enter collection.

| Prior native label | Cases | Teacher supplied options | With multiple options | Median count |
|---|---:|---:|---:|---:|
| Paid | 37 | 34 | 33 | 7 |
| Failed | 22 | 19 | 18 | 5.5 |

The three paid cases without teacher options had public estimated height below the teacher's threshold. Their original paid motions remain available. The three unsolved misses were 15222, 8156 and 12478. The collection used 133.8 CPU seconds. It logged 523 long candidate evaluations. The earlier issue time, type of intervention and acceptance rule all differ from TT626, so these counts alone cannot isolate the benefit of moving earlier.

[Protocol](protocol.json) · [Results](summary.json) · [Collector](../../scripts/experimental/tt628_coordinated_sets.py) · [Audit](../../scripts/experimental/tt628_report.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt628_coordinated_sets "$i" & done
wait
python -m scripts.experimental.tt628_report
```
