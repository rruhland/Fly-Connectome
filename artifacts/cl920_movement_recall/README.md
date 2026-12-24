# CL920 · Remembering the old movement offered one fragile rescue

[Protocol](PROTOCOL.md) · [Trials](../../scripts/continual/movement_recall.py) · [Audit](../../scripts/continual/movement_recall_score.py) · [Results](results.json) · [Tests](../../tests/test_stroke_attribution.py)

Reissue the earlier CL404 motor with each placement input on all 66 [CL919](../cl919_landing_freedom/README.md) flagged states. Hold the forecast and simulator prefix fixed. Also try an equal command blend with the current direct stroke. Verify nominal and two 1 mm height comparisons. Placement here labels a query to memory. It does not guarantee the outgoing trajectory.

| Movement | Contacts | Legal | Stable | Wins displaced | Mean command variation |
|---|---:|---:|---:|---:|---:|
| Current | 44 | 28 | 16 | 0 | 3.10 |
| Old left | 38 | 6 | 4 | 22 | 3.92 |
| Old middle | 38 | 11 | 6 | 17 | 3.92 |
| Old right | 37 | 14 | 5 | 14 | 3.97 |
| Blend left | 38 | 20 | 10 | 9 | 3.37 |
| Blend middle | 39 | 24 | 11 | 5 | 3.37 |
| Blend right | 39 | 24 | 12 | 5 | 3.40 |

Even choosing with the answer revealed, the alternatives recovered zero CL909 faults and just one CL914 fault. All three blends rescued the same shot and none survived both height changes. Stop before learning a selector. Variation sums absolute changes over the proposed movement and excludes recovery. These are isolated interventions. Recorded CPU 57.04 seconds.

With CL917 and CL919 records run `python -m scripts.continual.native_batch movement_recall 0 1 2 3` then `python -m scripts.continual.movement_recall_score`.
