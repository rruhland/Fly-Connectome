# Vision 02 · One reversal ahead

Run `python -m scripts.continual.bounce_rebound_score` and
`python -m scripts.bouncing.appearance_score` in the project root.
See [protocol](PROTOCOL.md), [pixel errors](impact.json) and
[detection counts](appearance.json). Reusing the Vision 01 tracks makes
this a development comparison. Predictions are scored before observation.

| Mean crossing error (px) | n | Free | Velocity | Fixed | Learned |
| --- | ---: | ---: | ---: | ---: | ---: |
| CL692 | 50 | 81.75 | 58.00 | 17.79 | 16.00 |
| CL692 skip 1/7 | 48 | 94.72 | 66.19 | 26.86 | 24.00 |
| CL692 thin | 42 | 80.15 | 53.27 | 18.20 | 16.82 |
| CL694 | 62 | 80.86 | 56.36 | 14.71 | 14.15 |
| CL694 skip 1/7 | 54 | 99.22 | 71.00 | 22.73 | 22.03 |
| CL694 thin | 48 | 79.83 | 50.56 | 20.41 | 19.76 |

All six comparisons meet the screen. Between-contact errors remain within
10% of free flight. The largest gain comes from knowing when to reflect.
The fitted impulse offers a small further gain. Thin means new noise and
view rotations, dropping every third paired observation. This approximates
20 Hz with irregular gaps. No changes to the underlying ball dynamics.
Crossing error remains substantial, especially at low frame rates.

The simple synthetic detector test found 360/360 shifted, blurred balls
across five hues and white, versus 60/360 for the orange mask. Both had
0/120 detections during absence. Reacquisition follows four missing frames.
The background has a rectangular distractor. Another sphere, similar color
in adjacent objects or partial occlusion can confuse this test's winner.

The detector was tuned on local held views, including the dim views, and
on a wrist view of the ball touching the red paddle. In a subsequent
ten-second stationary window Auto returned positions in 199/199 table
and 191/200 wrist frames at 20 fps each, with zero reversals. The prior
threshold returned only 2/165 wrist positions on that scene. Frames are
correlated, and cameras don't establish ground truth. No physical moving
ball or paddle is scored here. Private images and tracks stay local.

## Later live checks

Detection on the same stationary wrist scene later dropped to 110/200.
Allowing partial silhouettes only in the vicinity of an existing detection
gave 150/200. Segmenting an additional band from the tracked core hue and
saturation yielded 200/200 on each camera in two subsequent windows,
with zero reversals. Capture conditions were not controlled between
windows. These are development observations, not a motion benchmark.
The controlled color totals were unchanged. A synthetic drop followed by
rest exposed a false-positive loop (23 reversals for one bounce). Breaking
the ballistic track at rest retains the contact estimate and counts one.
Tests exercise rest, shifted blade, hue wrap, independent clocks, static
scenes and wrong-time pair rejection.
