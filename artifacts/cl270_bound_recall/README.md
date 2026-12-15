# CL270 · Redistributing a blocked adjustment recovered no complete misses

[Plan](PROTOCOL.md) · [Readout](../../scripts/continual/bound_recall.py) · [Trials](../../scripts/continual/bound_trials.py) · [Scoring](../../scripts/continual/bound_score.py) · [Results](results.json)

At 31 of 85 earned cues the CL241 demonstration adjustment exceeded at least one joint stop before command clipping. These included 12 of 15 complete misses. Retain the same demonstration. When a limit is exceeded, condition its linear body map on reaching the bound. The remaining joints and timing can compensate according to their covariance in the original readout. At most six adjustments, fixing one variable each time. No simulation or teacher in this calculation.

| Movement | Contacts | Legal A / B | Stable A / B | Legal saved / lost |
|---|---:|---:|---:|---:|
| Original | 70 | 40 / 17 | 36 / 13 | 0 / 0 |
| Clip the goal | 69 | 40 / 18 | 37 / 13 | 1 / 0 |
| Redistribute | 69 | 41 / 18 | 36 / 13 | 2 / 0 |
| Hold timing fixed | 69 | 40 / 18 | 36 / 13 | 2 / 1 |

All alternatives failed to touch any of the 15 original misses. Redistributing saved launches 6783 leg 7 and 13476 leg 3. Both were already among the six losses recoverable in CL261. One stable win gained and one lost. The net nominal gains do not meet the missed-contact gate. Stop adjusting this single demonstration. Distinguish a missing practice stroke from a poor cue or a physical limit.

All original commands, approaches and awards reproduced on the matched cuts. Native motion was simulated once per distinct command sequence on each input, 177 sequences plus ±1 mm at every legal result. Under CL161 settings run `python -m scripts.continual.bound_trials 0` and repeat with 1, then `python -m scripts.continual.bound_score`. 22.46 CPU seconds.
