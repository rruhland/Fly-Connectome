# When can a single teacher decision repair a repeated miss?

Late guidance saved four of six opening failures and kept all six successes. Early guidance did worse than leaving the learner alone. The full instructor returned all twelve. This localizes a useful point for training on these **selected** shots. The instructor uses search and cannot count as the deployed learner.

| Intervention from first public cue | Rescued | Retained | Teacher decisions per shot | CPU s |
|---|---:|---:|---:|---:|
| Original TT615 carried learner | 0/6 | 6/6 | 0 | reused |
| First five ticks | 0/6 | 5/6 | 1 | 22.0 |
| Ticks 10 through 14 | 4/6 | 6/6 | 1 | 25.6 |
| Ticks 0 through 19 | 6/6 | 6/6 | 4 | 38.4 |

Use all six TT615 warm opening faults and six paid controls chosen by nearest assignment index without replacement in the same exposure. The original learner runs from its actual start memory. Replay exactly through the first intervention. Keep updating its sensors and its forecast history while the training-only TT476 coach controls the specified clocks. Hand it back the body it actually reached. Grade until the first return or fault. All 36 branches reproduced their assigned native arrivals. No later rally outcome is inferred.

The late interventions used one query each. On all four rescues the teacher picked a demonstration or a spatially adjusted demonstration. Its search checked the consequences of alternative actions. The next test strips away that search and asks how much is available from direct public recall of the underlying movements. This result cannot separate the importance of time from the different sensory information and different movements available later.

[Registration](protocol.json) · [Results](summary.json) · [Teacher trial](../../scripts/experimental/tt618_teaching_window.py) · [Audit](../../scripts/experimental/tt618_report.py)

```bash
for i in 0 1 2; do python -m scripts.experimental.tt618_teaching_window "$i" & done
wait
python -m scripts.experimental.tt618_report
```
