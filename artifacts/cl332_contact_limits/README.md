# CL332 · One opening saved, no later miss recovered

[Protocol](PROTOCOL.md) · [Native trials](../../scripts/continual/contact_limits.py) · [Verification](../../scripts/continual/contact_limits_score.py) · [Results](results.json)

| Direct motor | Eight openings, contacts / legal / targets | Nine later shots, contacts / legal / targets |
|---|---|---|
| CL313 independent limiting | 8 / 6 / 4 | 5 / 3 / 3 |
| Redistribute clipped motion | 8 / 7 / 5 | 5 / 3 / 3 |

**Stop.** The correction changed the first command on 15 of 17 attempts. It saved opening 14263 without a displaced win. It failed to recover any of the four later misses, despite large local error reductions in CL331. Do not tune learned gains on this basis. The primary comparison conditions on each actual earlier camera cue and original game history. The saved opening does not add a win to an actual streak.

All 17 native prefixes matched the original events and joint readings at the cue. All revised commands reissued from public histories. Unchanged command cases reproduced identical resolution events. Active command calculation took 3.85 ms at p99 excluding perception and initial cue generation. Worker CPU 44.59 seconds. In a scratch checkout under CL161 settings run `python -m scripts.continual.native_batch contact_limits 0 1` then `python -m scripts.continual.contact_limits_score`.
