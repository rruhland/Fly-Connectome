# CL492 · Process each image before interpolating the wrist pose

[Plan](PROTOCOL.md) · [Offline scheduling](../../scripts/continual/image_queue.py) · [Scorer](../../scripts/continual/image_queue_score.py) · [Scores](results.json)

Run the same ball detector on each frame in arrival order. Schedule registration and triangulation once both detections and the camera poses are available. Compare with holding the detector until registration. One serialized detector and a separate geometry worker. Late pairs break the wrist interpolation history. The exposures are simulated and the delivery schedules hypothetical. The software measures detection and geometry on local files, then replays both schedules on the same measurements.

| Work per pair | Short delay, wait | Short delay, early | Added 25 ms, wait | Added 25 ms, early |
|---|---:|---:|---:|---:|
| 5 ms | 0 | 0 | 85 | 85 |
| 8 ms | 23 | 0 | 136 | 136 |
| 12 ms | 115 | 0 | 185 | 185 |
| Measured costs | 10 | 0 | 101 | 101 |

Late pairs out of 213 across the same two CL491 recordings per row. The short delivery model adds 0–10 ms per image, shared jitter within each pair. At 5, 8 and 12 ms total work, early detection retained the exact CL491 nominal command prefix and expiry in both cases. At 25–35 ms of camera delivery even perfect scheduling here cannot consistently fit the remaining work into 50 ms. The wrist camera exposes 16.7 ms after the outside camera. No result includes real pickup, bus transport or calibration latency. A shadow termination produces no safety command.

Run `python -m scripts.continual.image_queue /private/path` using [CL489 inputs](../cl489_shadow/README.md), with integer nanosecond `outside_ready_ns` and `wrist_ready_ns` in each entry of frames.json. Use the actual availability times on the same clock as exposures and encoder samples. For the two CL466 recordings run `python -m scripts.continual.image_queue_score /path/center /path/changed`. Primary, 3.98 CPU seconds.
