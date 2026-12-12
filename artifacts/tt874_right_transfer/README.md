# A mirrored left skill did not solve right practice

[Protocol](protocol.json) · [Outcomes](summary.json) · [Code](../../scripts/experimental/tt874_right_transfer.py)

Use TT846 optical calibration to transform all nine TT820 movement demonstrations. Mirror the camera cue, body and commanded rates before applying feedback. Test on the first 12 historical TT775 openings. The TT817 physical partner requested right replies after each legal return, with regular fallback. Each assignment lasted one native point. Everyone kept the TT861 timing state and continued timing updates.

| Rule | Legal | First six | Right cue paid | Mirrored movement paid |
|---|---:|---:|---:|---:|
| Base only | 49 | 22 | 21/29 | – |
| Transfer left outcomes, update on right | 45 | 20 | 18/27 | 0/4 |
| Learn only on right | 42 | 17 | 15/25 | 0/5 |
| Always mirror on right | 35 | 19 | 10/22 | 10/22 |

All legal shots received answers. Right cues are optical projections beyond 30 cm at first sight. The carried arm changed four first actions, lost two paid returns and rescued no failures. Selecting a mirror when local experience predicted poor base performance exposed cases where both skills struggled. Stop this symmetry transfer. No right-specific coaching was used. About 366 worker CPU seconds.

Run `python -m scripts.experimental.tt874_right_transfer 0` through 3 and then `report`.
