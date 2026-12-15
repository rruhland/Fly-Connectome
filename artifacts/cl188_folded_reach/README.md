# CL188 · The fitted arm can get close without finding a return

[Protocol](PROTOCOL.md) · [Flight and geometry](../../scripts/continual/folded_reach.py) · [Score](../../scripts/continual/folded_score.py) · [Results](results.json)

The original folded posture accounted for **48 of 48** observed successful controls. Median blade-center error at those contacts was 2.95 mm, maximum 4.10 mm. The earlier successful practice target on 17 also lies on that side, with a 42.2 mm center gap. Each teacher found options passing every screen for all 48 controls and case 17. The stock counts matched all 14 historical CL186 cases.

| Seven high misses with at least one folded option | Stock | Focused |
|---|---:|---:|
| Sampled center within 97 mm | 6 | 7 |
| TT2242 face crossing | 4 | 4 |
| CL034 drive | 0 | 0 |
| Drive and travel | 0 | 0 |

Across equal 524,288 point samples, focusing on folded shapes increased face crossings from 60 to 607. Neither produced a folded drive on any of the seven. Three of six additional misses had drive and travel options under both distributions. The first two rows use different roll choices, so counts by pose are not nested. The relaxed lower bounds on folded center distance were 24–67 mm for the seven, even with the original window. These bounds rule out none of the seven. A center within the outer sphere does not establish face contact or a legal shot.

The bound gives the distal segment free direction and pan unlimited rotation, then queries shoulder and elbow on a grid. It subtracts a link-length allowance for half a cell on each axis, lateral and roll offsets and half the longest ball sample interval in space. This applies to the fitted optical model and piecewise linear sampled path. It certifies neither physical reach nor impossibility. Flight and outcomes are diagnostic only.

Check the constrained aim once before changing installation. Reproduce with `python -m scripts.continual.folded_reach` for missing shards and `python -m scripts.continual.folded_score` to verify pins and recompute the summary. Worker CPU time was 147.19 s excluding imports.
