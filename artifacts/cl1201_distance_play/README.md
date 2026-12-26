# CL1201 · Moving the external camera back during setup

[Protocol](PROTOCOL.md) · [Study](../../scripts/continual/distance_play.py) · [Replay](../../scripts/continual/distance_play_score.py) · [Results](results.json) · [Tests](../../tests/test_frame_space.py)

The [static visibility gain](../cl1200_frame_fit/README.md) did not translate into additional powered hits on [CL1199](../cl1199_frame_play/README.md). The simulated operator moved back 44.3 and 44.5 mm on two installations, with up to 12% error in the requested distance. The other two retained their angle-only trajectories exactly. The player repeated its calibration without receiving any adjustments as input.

| Condition | Starts / 32 | Powered second on first drop / 4 | Powered seconds | Pairs | Triples | Total powered hits | Median / best |
|---|---:|---:|---:|---:|---:|---:|---|
| Angle only | 31 | 2 | 21 | 7 | 3 | 35 | 1 / 5 |
| Angle and distance, joints frozen after setup | 31 | 2 | 20 | 5 | 2 | 30 | 1 / 5 |
| Angle and distance, updating | 31 | 2 | 20 | 7 | 3 | 34 | 1 / 5 |

Both new conditions had six powered hits on initial drops. No held activations or sustained preparation flags. Three updating runs remained open at two seconds. Ongoing joint learning gained 0, 0, 1 and 3 hits by installation with no displaced seconds, pairs or triples. Matched rapid turns were 2.49 vs 2.33/s and jerk per speed 712 vs 740.

Against angle only, rapid turns were 2.25 vs 2.38/s and jerk per speed 712 vs 709. The wider view lost the only powered hit at .54 rebound on 119926. The same two pairs and one triple were lost against unchanged placement as in CL1199. The comparison passed against fixed tilt and frozen learning only. Keep distance advice as an aid to inspecting saved pictures. These four simulated setups do not establish better play from widening the view.

Reproduce after CL1199 with Python 3.12, NumPy, OpenCV and Node. Python CPU 488.42 s including replay, excluding Node.

```sh
python -m scripts.continual.native_batch distance_play 0 1 2 3
python -m scripts.continual.distance_play_score
```
