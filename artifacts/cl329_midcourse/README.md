# CL329 · The first 100 ms still leave time to recover

[Plan](PROTOCOL.md) · [Native intervention](../../scripts/continual/midcourse.py) · [Rebuild](../../scripts/continual/midcourse_score.py) · [Results](results.json)

On each of the 16 first offers after the two CL328 changes, reproduce the recorded movement to a given tick. With the same request for posture, velocity and time, change the inverse of the command mapping and recompute the local reference from the observed starting encoder and issued commands. Then continue the servo in native physics. The stored estimate comes from replaying the learner through game eight, including mistakes. The public rule compares one-step joint prediction errors under this estimate and the ordinary mapping. It has no access to the true current mapping. The choice of **when to archive** is supplied. Within each comparison every earlier history is from the original experiment. These are individual shot interventions, with no ongoing exposure to consequences of the revised policy.

| Correction | Ordinary at 0 / 100 / 200 ms | Altered again at 0 / 100 / 200 ms |
|---|---|---|
| Original CL328 factual | 2 / 2 / 2 | 1 / 1 / 1 |
| True mapping supplied | 7 / 7 / 6 | 6 / 6 / 6 |
| Correct choice of remembered mapping supplied | 7 / 7 / 6 | 3 / 5 / 5 |
| Always ordinary | 7 / 7 / 6 | 2 / 2 / 2 |
| Always stored | 2 / 2 / 2 | 3 / 5 / 5 |
| Choose from current encoder readings | — / 6 / 6 | — / 4 / 4 |

**Both pilot criteria passed.** Six encoder transitions sufficed to select the correct mapping on seven of eight attempts in each condition. This saved four ordinary and three recurrent openings, with zero factual wins displaced. Both panels contributed in each condition. Always reverting to ordinary at this time scored nine overall against ten for the public rule. Relative to that simple control the public rule gained three and displaced two. On 14838 the correct choice came too late at 200 ms. On 8175 using the remembered mapping hurt even though the altered coupling had returned. The true transformation and its estimate are materially different.

Factual commands, observed joints and events matched. Each branch prefix used the same commands and observations up to the intervention. The public choice was independently reissued using only the matched prefix, with identical predicted losses. All 160 native branches took 394.31 worker CPU seconds excluding compilation. Under CL161 settings run `python -m scripts.continual.native_batch midcourse 0 1 2 3` and `python -m scripts.continual.midcourse_score` in a scratch checkout.

Next use a continuously formed memory in whole games. Include a control which applies the same known ordinary mapping at 100 ms regardless of observations. Also check how much of any gain is rebuilding the reference.
