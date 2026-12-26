# CL1421 · Slow images can break a good track

[Protocol](PROTOCOL.md) · [Camera](../../scripts/continual/sparse_camera.py) · [Checks](../../scripts/continual/sparse_camera_score.py) · [Results](results.json)

A 48 ms external interval on CL1420 with a 48 ms wrist in rooms 1 and 3 lost three release detections. This isolates the slower cadence seen on the real setup. Exposure duration, initial stationary views and actuator cadence stayed the same. The old tenth-frame diagnostic assumed that frame was before release. The verifier here uses the final strictly pre-release picture for that diagnostic. The player still uses only delivered images.

- **29/32 active vs 32, four holds remained inactive.** The three losses all passed clearance but failed continuity. Until the first clearance or end of each recording, 150 of 167 skipped wrist pictures contained a ball mark across the 36 offers. In 142013 and 142026 the paired observations left 96 ms gaps around departure or clearance despite one and two intervening marks. In 142023 the two views first showed displacement 64.6 ms apart, beyond 60 ms. [CL1423](../cl1423_wrist_queue/README.md) replays the additional real detections from the simulated streams.
- **23 powered hits vs 24** under CL1420 scoring. One gain on 142007, losses on 142013 and 142026. The third missed activation had already failed to score. Hits by room 5 / 1 / 5 / 12. Same first drops 1 / 0 / 0 / 2 and seven pairs. At 35–55 mm the totals were 28 / 24 / 23 / 20 / 14. Four-measure matches to Desk 65 fell from six to four of eight.
- Across 20.50 matched seconds on 29 releases, measured rapid reversals fell from 1.463 to 1.073/s, issued from 3.756 to 2.927/s. Median measured post-command path .695° vs .813°. These windows exclude the missing activations.

Run `python -m scripts.continual.native_batch sparse_camera 0 1 2 3`, then `python -m scripts.continual.sparse_camera_score audit` and again without arguments. Generation 171.97 CPU s, replay and scoring 32.64 s excluding an interrupted diagnostic.
