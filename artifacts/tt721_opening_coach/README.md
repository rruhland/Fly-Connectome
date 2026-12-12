# Nine opening repairs from training-time decisions

**The earlier intervention advantage survived native physics.** On the ten TT719 opening misses, the training model selected a change for each phase by nominal legality then minimum cost. For the final comparison, let the model pick the phase as well. Freeze every choice before the native interventions.

| Teacher authority | Actual legal returns / 10 |
|---|---:|
| Unchanged | 0 |
| Finish only | 4 |
| Approach only | 7 |
| Same change in both | 7 |
| Model chooses timing and direction | 9 |

Timing selection recovered all but index 16. It earned the ninth return on index 27 even though no TT720 alternative was nominally legal there. All 40 short trials from the first cue were reissued independently from the saved state, matching events, score and duration. The combined comparison reuses one of the three measured interventions for each opening. CPU time was 35.3 seconds.

This is training authority on deliberately selected misses. It provides no estimate of the cost of changing a successful movement. The altered first ten commands use the archived TT553 commands as a starting point. The finish has actual native encoder feedback and the archived camera estimate from cue +10. [TT722](../tt722_opening_refresh/README.md) checks these two limitations. No teacher search is allowed during learner deployment.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt721_opening_coach.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt721_opening_coach "$i" & done
wait
python -m scripts.experimental.tt721_opening_coach report
```
