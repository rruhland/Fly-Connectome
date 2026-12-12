# Should the opening movement also be used in rallies?

**Restrict it to the first received ball of each point.** The frozen TT728 pulse rescued 13 modeled follow-ups but spoiled 18. On four re-serves all four were legal either way. The 48 openings used in fitting were excluded. All histories are from TT712. Use the same TT670 rehearsal as TT724, substituting the causal pulse while preserving the recorded baseline approach commands as a reference.

| Later shots in rallies | Count | Model agrees with ordinary native label | Ordinary | Pulse | Saved | Lost |
|---|---:|---:|---:|---:|---:|---:|
| TT708 | 324 | 314 | 300 | 296 | 6 | 10 |
| TT710 | 317 | 309 | 297 | 296 | 7 | 8 |

Cost 96.7 CPU seconds in workers. This tests single-shot consequences on already visited states. A change in opening movement can change all subsequent shots in live play.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt730_following_reflex.py)

```bash
python -m scripts.experimental.tt730_following_reflex run
```
