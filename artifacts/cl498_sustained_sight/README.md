# CL498 · Five sightings on a longer table approach

[Plan](PROTOCOL.md) · [Simulation](../../scripts/continual/sustained_sight.py) · [Scoring](../../scripts/continual/sustained_sight_score.py) · [Evidence](results.json)

On the two overlapping CL467 histories, 147 of 161 offers had enough inward history. Reconstruct the first four commands before revising from the latest camera reading. Reissue the same motor tape under ±1 mm offsets to test stability. A total of 2,256 native branches were evaluated. The histories include the same incoming balls under different previous decisions. They cannot be counted as independent replications.

| Legal / stable | A, 70 offers | B, 77 offers |
|---|---:|---:|
| Original | 51 / 48 | 59 / 55 |
| Raw revision | 54 / 49 | 61 / 57 |
| Table then online | 54 / 49 | 61 / 57 |
| Table frozen | 54 / 49 | 61 / 57 |
| Cold online | 54 / 48 | 61 / 57 |
| Half | 53 / 49 | 60 / 57 |
| Directional agreement | 51 / 48 | 59 / 56 |

No displaced legal wins. Raw, online and frozen saved 3452 leg 1, 10556 leg 0 and 8413 leg 1 on A and the latter two on B. Only 10556 was a stable rescue. The plan required two distinct stable rescues. Stop this approach and preserve [CL486](../cl486_live_revision/README.md). These are isolated decisions with the historical future held fixed. They do not change the live median.

Use `python -m scripts.continual.native_batch sustained_sight 0 1 2 3` then `python -m scripts.continual.sustained_sight_score`. The common_optics agent suggested the directional comparison. Primary implemented and graded. 102.33 worker CPU seconds in 65.48 seconds elapsed.
