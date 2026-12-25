# CL1028 · A single drop taught how the paddle moves in the image

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/play_clock.py) · [Results](results.json)

**A filter learned on the first drop brought end-of-attempt timing error down to 4.27 ms from 9.82 ms under a changing delay.** It also helped at the start of the next offer. Filter fitting used the startup clock estimate as its reference. The learner had no exposure labels.

Use quantized joint readings and nominal height derivatives near Ready. Fit eight taps from changes in height to apparent blade movement, allowing the camera scale to vary. In later play compare predicted movement with delivered blade centroids over a grid of exposure ages. The baseline rigid projection omits the learned response. The table control takes the best of four prior filters for each attempt.

| Mean absolute error, ms, 44 subsequent releases | First-drop filter | Rigid | Table bank | Startup | 50 ms |
|---|---:|---:|---:|---:|---:|
| Prior offer carried into this one | 6.11 | 15.48 | 12.20 | 9.82 | 12.34 |
| At 0.5 s | 5.45 | 11.41 | 7.80 | 9.82 | 12.34 |
| At 1.0 s | 4.05 | 15.25 | 11.02 | 9.82 | 12.34 |
| End | 4.27 | 15.68 | 12.48 | 9.82 | 12.34 |
| End, unchanged clock | 2.77 | 14.50 | 11.27 | 2.00 | 9.25 |

End errors on later offers with the learned filter by session were 1.73, 4.91, 7.64 and 2.82 ms. The largest benefits over the rigid projection were on the two flexible attachments. On the four held controls under either schedule, 3.0 ms vs 2.0 startup. Keeping startup was slightly better when nothing changed.

Replay shifts the transport stamps on [CL1025](../cl1025_session_clock/README.md) exposures and applies the processing deadline before every read. No rerendering, different action or new frame beyond the archived stream. Some late frames can fall outside the available window. This does not establish behavior with a new camera. [CL1029](../cl1029_changing_clock/README.md) tests actual control.

Run `python -m scripts.continual.play_clock`. .54 Python CPU seconds.
