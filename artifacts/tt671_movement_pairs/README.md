# How much room is there to learn two motor decisions?

**Stop before fitting a selector.** Hindsight across all 54 combinations yielded 144 legal shots on 148 TT568 approaches, short of the required 145. Every fixed alternative earned fewer than the baseline's 133. Joint choice substantially enlarged the set of available good placements, but how to make that choice causally remains open.

| Information available to the diagnostic | Legal available | Legal and setup ≥1 m available |
|---|---:|---:|
| TT553 preparation and TT655 finish | 133 | 83 |
| Best of six preparations with TT655 finish | 141 | 122 |
| Best of nine finishes with TT553 preparation | 140 | 121 |
| Best of all pairs | 144 | 141 |

Measured from 960 paid teacher strokes after excluding each stroke's game from its predictor, the leading two early movement deviations explain 50.0% of residual variance, and four late deviations explain 66.1%. Use one standard deviation in either direction per mode plus unmodified drives. That gives five TT669 preparatory reflexes plus the recorded pupil, and nine finishes with identical TT655 joint feedback. We reobserve at +5 before issuing the second half of a learned preparation. All finishes use the latest +10 optical vector and react to the posture induced by the preparation. TT670 estimated those postures for the five new arms. The recorded pupil supplied its own public history through +10 for the original preparation.

All 148 original scores agreed with TT666 and all 59 common prior scores agreed with TT670 to 1e−8. Indices 60, 89, 112 and 115 had no legal combination. Rehearsing 7,992 combinations cost 154.7 CPU seconds. These results are retrospective nominal capacity, with no new live games, selection or transfer claims.

[Protocol](protocol.json) · [Results and movement counts](summary.json) · [Practice](../../scripts/experimental/tt671_movement_pairs.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt671_movement_pairs "$i" & done
wait
python -m scripts.experimental.tt671_report
```
