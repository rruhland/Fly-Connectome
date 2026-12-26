# CL1259 · Keep lateral observations through vertical reversals

[Protocol](PROTOCOL.md) · [Tracker](../../scripts/continual/edge_track.py) · [Scoring](../../scripts/continual/edge_track_score.py) · [Tests](../../tests/test_camera_future.py) · [Results](results.json)

On CL1253 balanced the side estimate was available on 3 of 11 edge exits in slots two to four. Preserve raw extrapolation where available. In the gaps independently fit up to four lateral observations without clearing the fit when height reverses. Use the estimated delay and predict 100 ms ahead. Missing or old observations remain unavailable. All 20 held offers across players remained silent.

| Estimator | Visible / 85 | MAE mm | Visible exits / 11 | Exit MAE mm | Flagged exits | False warnings on visible inside |
|---|---:|---:|---:|---:|---:|---:|
| Raw only | 55 | 3.19 | 3 | 9.47 | 3 | 0/44 |
| Carry recent raw | 74 | 4.06 | 7 | 9.63 | 7 | 0/57 |
| Hold latest position in gaps | 77 | 6.55 | 8 | 21.40 | 5 | 0/59 |
| Lateral track in gaps | 77 | 3.85 | 8 | 9.75 | 8 | 0/59 |

The 60 mm warning is about lateral clearance. It does not classify all misses or guarantee a miss. It flagged 15 of 18 visible near-rim crossings including successful contacts. Both exits after a powered pair were now visible vs zero with raw alone. Among the other four policies exit coverage rose from 3–5 to 7–10, at 7.67–10.09 mm mean error, with at most two false warnings per policy. Same releases and post hoc diagnostic. Worth testing in action. No evidence yet of recovered bounces. The arm might need a correction on the preceding contact.

Run `python -m scripts.continual.edge_track_score`. Python CPU 2.30 s.
