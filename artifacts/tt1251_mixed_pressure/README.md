# Mixing early drives, extreme wings and high arcs

The [mixed partner](../../scripts/experimental/tt1250_mixed_pressure.py) answered **36 of 36** legal arm shots on 12 complete practice starts. The SO-101 legally returned **24 of those 36** after opening successfully on all 12. Median streak was **3**, longest **5**. A 36-shot sample cannot establish a 99% reply probability. The same online incumbent played all 12, carrying memory. No changes to the near player or original gripper.

![Contact positions and post-bounce timing](../tt1252_pressure_audit/shots.png)

The opponent draws a fresh request after seeing the arm shot. It favors a faster counter after a slower or higher delivery. [TT1225](../tt1226_height_probe/README.md) searches physical strokes that can deliver high arcs or wide angles through timed reachable points. [TT1182](../tt1189_early_games/README.md) seeks earlier interceptions and deeper returns. Both use the [fixture guard](../tt1221_clamp_audit/README.md) here. The original repair logic remains available. The arm sees neither the request nor the preview.

| Actual contacts on earned replies | Legal | Total |
|---|---:|---:|
| At least 40 cm to the left | 3 | 3 |
| At least 40 cm to the right | 7 | 9 |
| At least 1.25 m high | 4 | 5 |
| Incoming pace at least 3.9 m/s | 3 | 10 |
| Incoming pace below 3.1 m/s | 10 | 12 |
| Less than 150 ms after bounce | 0 | 4 |
| Two or more large changes | 10 | 21 |
| Consecutive shots each with multiple changes | 2 | 6 |

Rows overlap. Pace uses the longitudinal component at y = −1.10 m. [Changes](../tt1185_switch_audit/README.md) use the preceding physical delivery within the same point. The arm legally returned two successive contacts at x = +.42 and −.42 m on start two. The opposite order occurred on start three. All 36 earned replies contacted the paddle. Missing the table after contact remains a critical failure.

The [scheduled comparison](../tt1186_rapid_control/README.md) had 30% multiple changes on these historical opening assignments. Mixed play achieved 58.3%, above the original relative gate but short of the additional 60% target. [TT1187](../tt1187_switch_games/README.md) achieved 81% and had fewer extremes. Keep both partners. Low contacts below .95 m were absent and only one was deeper than −1.60 m. The median time from bounce to contact was 250 ms and the arm struck every 1.587 s at the median. [Human sample](../tt1190_human_cadence/README.md) medians were 150 ms and 1.150 s.

All 12 initial assignments and prior memories at enrollment matched the TT1186 design. Two opening feeds gave no playable ball and the assigned replacements earned no credit themselves. All 12 complete streaks ended on an arm fault. No interruption was caused by the opponent or a blocked bounce. [Independent native reissue](switch.json) matched 5,122 controls and 96 racket contacts. The [original gripper issue](../tt1062_bounce_optics/README.md) remains. These games used stationary stereo and cannot establish wrist performance.

[Plan](protocol.json) · [Scores](summary.json) · [Paired openings](comparison.json) · [Detailed audit](../tt1252_pressure_audit/README.md) · [Runner](../../scripts/experimental/tt1251_mixed_pressure.py)
