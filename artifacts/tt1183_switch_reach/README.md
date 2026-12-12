# TT1183 · Were missed shots within the sampled arm reach?

All **six untouched replies** in the [TT1187 switching games](../tt1187_switch_games/summary.json)
crossed a timed, physically attained blade patch before the point ended.
Four matched TT273 and two matched TT261. The other 20 earned deliveries
touched the arm. The [TT1189 early partner](../tt1189_early_games/summary.json)
delivered 19 earned replies and all 19 touched the arm. Contact includes
failed returns.

| Untouched TT1187 shot | Leg | X (m) | Y (m) | Z (m) | Forward (m/s) | Time since far release (s) |
|---|---:|---:|---:|---:|---:|---:|
| 5979 | 2 | −.345 | −1.131 | 1.188 | 2.415 | .737 |
| 12319 | 1 | .263 | −1.102 | 1.007 | 2.895 | .631 |
| 7709 | 2 | .321 | −1.151 | 1.136 | 2.313 | .736 |
| 5717 | 1 | .339 | −1.062 | 1.106 | 2.327 | .715 |
| 15284 | 1 | .395 | −1.348 | .996 | 2.729 | .679 |
| 4360 | 5 | −.185 | −1.102 | .907 | 3.034 | .454 |

Each row shows one admissible crossing along the actual flight.
The [TT1015 reconstruction](../../scripts/experimental/tt1015_incoming_coverage.py)
starts at observed table separation and ends just before contact or the
terminal event. The largest position discrepancy at that endpoint was
below 2 × 10⁻¹⁵ m. The original atlas tests check finite radius, direction,
speed and phase on poses attained from ready. These checks do not prove the
arm could recover to the right pose from its specific previous swing.
There is no extension through a known collision. If an arm touches before
a qualifying patch, the receipt records direct contact instead.

## How much time can the far stroke save?

| Median elapsed seconds across all earned deliveries | TT1187 | TT1189 |
|---|---:|---:|
| Previous far strike to arm shot landing on far side | 1.442 | 1.438 |
| That landing to next far strike | .165 | .181 |
| Between consecutive far strikes | 1.632 | 1.623 |

The first interval is a lower bound on the gap if the opening and arm
motion are held fixed. The far player must let the returned ball bounce.
The medians describe separate distributions and need not add up.
Eight of 19 TT1189 deliveries used the earlier strike search. Its one
unanswered legal arm shot hit the far right table edge at x = .76248 m.
The ball then left the table at 3.35 m/s sideways. The stock defensive
search found no reachable carriage displacement among its 6,144 samples.
This loss remains in the partner reliability denominator.

Run `python -m scripts.experimental.tt1183_switch_reach` from the
repository root. The audit checks signed game files and reconstructs every
earned flight. No observations enter live training.

[TT1187 summary](switch.json) · [TT1187 receipts](switch.json.gz) ·
[TT1189 summary](early.json) · [TT1189 receipts](early.json.gz) ·
[Code](../../scripts/experimental/tt1183_switch_reach.py)
