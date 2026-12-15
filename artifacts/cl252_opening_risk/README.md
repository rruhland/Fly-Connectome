# CL252 · One previous fault can identify a serve worth changing

[Protocol](PROTOCOL.md) · [Learning rule](../../scripts/continual/serve_risk.py) · [Scorer](../../scripts/continual/serve_risk_score.py) · [Results and neighbors](results.json)

Use only the 80 earlier CL144 opening awards and early public readings. The current [CL251](../cl251_serve_transfer/README.md) 32 opening launches are disjoint from those and from CL241 practice. Select the early rally motor if the original had a majority of faults nearby. Otherwise keep the original. The optical estimate and five current joint values define proximity. No award from a comparison opening enters the frozen decision.

| Selector | Replaced of 32 | Legal A / B | Stable total | Saved / displaced |
|---|---:|---:|---:|---:|
| Original | 0 | 15 / 13 | 21 | 0 / 0 |
| Wide turn | 0 | 15 / 14 | 22 | 1 / 0 |
| Always early | 32 | 10 / 10 | 19 | 3 / 11 |
| First 8 or first 32 practice | 0 | 15 / 13 | 21 | 0 / 0 |
| Five neighbors | 2 | 15 / 14 | 22 | 1 / 0 |
| Five with continued updates | 2 | 15 / 14 | 22 | 1 / 0 |
| Cold updating | 0 | 15 / 13 | 21 | 0 / 0 |
| Five by packet alone | 3 | 14 / 13 | 20 | 0 / 1 |
| Nearest alone | 5 | 16 / 15 | 24 | 3 / 0 |

**The primary rule failed.** Only one of four original failures was surrounded by a majority of earlier failures. The other three had two, one and zero failures among their five neighbors. Updating the original risk after each chosen original action did not improve the result. The prespecified nearest-only comparison rescued all three recoverable faults and preserved every win. This is a secondary result on known inputs. The policy applies a practiced alternative when the closest precedent failed, without knowing that the alternative will work. [Replicate separately](../cl253_risk_repeat/PROTOCOL.md) before leaving the archive. This score cannot establish improvements on subsequent balls.

Run `python -m scripts.continual.serve_risk_score` in the CL161 environment. About 1.26 CPU seconds on the matched native interventions.
