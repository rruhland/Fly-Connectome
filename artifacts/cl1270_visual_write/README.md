# CL1270 · Learn immediately and separate where experience is stored

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/visual_write.py) · [Replay](../../scripts/continual/visual_write_score.py) · [Results](results.json)

Track the current activation's regression statistics separately. Every delivered observation can alter the very next prediction. When the selected context changes, reapply those statistics exactly once to the retrieved fit. At the next activation consolidate only into the last selection. Use the [CL1269](../cl1269_body_camera/README.md) motion evidence or unexpected camera error relative to the original donor. The latter threshold comes from CL1251, also used to fit the donor, which could exaggerate novelty.

Mean absolute lateral / vertical errors at 100 ms in held ball radii. Same [CL1266 blocks](../cl1266_sensor_recall/README.md). Write uses motion for current retrieval and either source for final storage.

| Method | Recorded later | Sim first | Sim later | Recorded return |
|---|---:|---:|---:|---:|
| Uninterrupted | .470 / 1.569 | .265 / 1.133 | .286 / 1.076 | .472 / 1.405 |
| Single | .470 / 1.569 | .694 / 1.601 | .412 / 1.413 | .672 / 1.382 |
| Motion | .519 / 1.693 | .327 / 1.582 | .300 / 1.340 | .519 / 1.337 |
| Visual | .620 / 1.656 | .298 / 1.178 | .320 / 1.145 | .665 / 1.495 |
| Union | .509 / 1.595 | .298 / 1.178 | .320 / 1.145 | .543 / 1.432 |
| Write | .532 / 1.743 | .265 / 1.133 | .281 / 1.079 | .543 / 1.432 |

Write fully preserved first simulated returns on these records. Visual surprise sent all eight real and six of 29 graded simulated histories to the second memory. A mismatch with the donor need not mean the new experience belongs with other mismatches. On return to recordings, lateral error still exceeded the 10% allowance by about five percentage points. No replacement. Favor tests of shared body experience on changed commands and of independent, persistent view evidence. Camera forecasts alone do not establish retained play.

Run `python -m scripts.continual.visual_write_score`. Python CPU 5.28 s.
