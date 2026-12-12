# Learning which movement changes to try first

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt978_practice_order.py) · [Report](../../scripts/experimental/tt978_report.py)

Learn from the [TT956](../tt956_motion_planes/README.md) matrix of 43 approaches by 16 action changes. Rank the changes by how many unresolved faults they recover and how many prior wins they retain, in equal proportions. Freeze this four-attempt curriculum. On different launch IDs from TT919, TT934, TT957 and TT969, 28 public approaches qualified. All 28 original outcomes reproduced in rehearsal. TT934 contributed none after exclusions. The TT957 player had also been tested with a single live edit.

| Order | Recovered within four of 13 misses | First success cost, five if unresolved | First change retains out of 15 |
|---|---:|---:|---:|
| Uniform without replacement, exact expectation | 5.50 | 48.42 | 9.63 |
| Trained on wins | 6 | 42 | 9 |
| Trained on faults | 7 | 42 | 13 |
| Both | 6 | 43 | 9 |

The primary policy saved 11% of the capped cost, below the planned 15%, and found fewer than two additional solutions. Wins and both picked the same four actions in slightly different order. The faults-only policy did best here but on TT969 even that order saved only two of seven in four attempts. Five misses there and one earlier defeated all 16 changes. That limits the benefit of ordering these interventions. This is a practice assay that applies changes to a logged drive with live encoder feedback. It gives no streak credit.

Use `python -m scripts.experimental.tt978_practice_order run 0` for slots 0 to 2, then `python -m scripts.experimental.tt978_report`. The wrapper disambiguates the wins count and wins-only policy after the first report failed. No trials changed. Total trial cost was 132 CPU seconds.
