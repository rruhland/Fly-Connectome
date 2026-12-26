# CL1269 · One mistaken association can still damage retention

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/body_camera.py) · [Score](../../scripts/continual/body_camera_score.py) · [Results](results.json)

Repeat [CL1266](../cl1266_sensor_recall/README.md) with [the two learned actuator responses](../cl1268_varied_response/README.md). Use the familiar fit while observations are missing. The two-interval decision is available at about 67 ms. Reconsider once at about 167 ms in the revised condition. New labels update the fit active on receipt. Prior predictions stay fixed. Narrow and broad practice gave identical decisions and rounding to .1° preserved the two-interval result.

| Cue | Recorded later | Sim first | Sim later | Recorded return |
|---|---:|---:|---:|---:|
| Uninterrupted | .470 / 1.569 | .265 / 1.133 | .286 / 1.076 | .472 / 1.405 |
| Single fit | .470 / 1.569 | .694 / 1.601 | .412 / 1.413 | .672 / 1.382 |
| Two intervals | .522 / 1.780 | .445 / 1.531 | .326 / 1.297 | .541 / 1.338 |
| Revised at five | .519 / 1.693 | .327 / 1.582 | .300 / 1.340 | .519 / 1.337 |

Mean absolute 100 ms lateral / vertical errors in held ball radii. All graded simulation activations were associated with the familiar fit. Recorded 54 also fed that fit even after revision. Switching back to the intended fit cannot undo bad updates to it. Reject the method as a general solution to retention. [CL1270](../cl1270_visual_write/README.md) tests consolidation.

Run `python -m scripts.continual.body_camera_score`. Python CPU 4.36 s.
