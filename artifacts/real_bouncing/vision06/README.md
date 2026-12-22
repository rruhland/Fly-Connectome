# Vision 06 · Learn which optical clock predicts better

Run `python -m scripts.bouncing.adaptive_score`. [Design](PROTOCOL.md) and
[results](results.json). Two parallel trackers estimate independently from
the same camera packets. Before seeing each new position, choose the clock
with lower recent log error. After measuring, update an exponentially
weighted difference with 0.87 retention and clipped contributions. The
first choice uses receipt time. 640 trials of 200 synthetic frames include
both directions of a switch. The same random seeds are reused across timing
conditions. All comparisons use common predictions.

| Capture | Receipt / fit / adaptive next error (px) | Receipt / fit / adaptive height error (mm) |
| --- | --- | --- |
| Regular | 7.72 / 4.36 / 4.34 | 4.76 / 2.10 / 2.10 |
| Variable | 4.11 / 7.24 / 4.15 | 1.35 / 4.14 / 1.37 |
| Regular to variable | 5.99 / 5.92 / 4.45 | 3.55 / 3.29 / 2.16 |
| Variable to regular | 5.91 / 5.84 / 4.41 | 2.72 / 3.05 / 1.59 |

The primary criteria passed. The fitted clock was selected in 97.5% of
the 20 frames before switching to variable, 46.1% on the next 20 and 1.9%
on the last 20. In the opposite direction those rates were 4.1%, 53.5%
and 96.5%. Adaptation takes time. During the first 20 frames after a
switch the selected estimates lost 0.63 and 0.53 px respectively against
the newly favored clock. Current real exposure timing is unknown. The
[local replay tool](../../../scripts/bouncing/track_score.py) scores the
three clocks without changing deployed camera times or enabling motors.
