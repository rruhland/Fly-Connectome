# CL180 · Learning from RGB was fragile to wrist camera displacement

[Plan](PROTOCOL.md) · [Capture and verification](../../scripts/continual/visible_events.py) · [Results](results.json) · [Matched control](CONTROL.md) · [Shuffle](../../scripts/continual/event_shuffle.py) · [Control scores](shuffle.json)

On the extended wrist camera, practice yielded 12, 9 and 9 paired RGB updates. A frame received an update only if it contained candidate patches within four pixels of the RGB ball estimate and others more than ten pixels away. The learner accumulates equal-weight second moments of foreground and background features per frame, then solves a regularized linear readout. No absolute position, time or RGB enters its event-only predictions. The positive-only comparison uses distance to the average positive feature vector.

| Method | Original hits / wrong | Changed hits / wrong | Faster wrist rotation hits, original / changed |
|---|---|---|---|
| RGB | 89 / 0 | 45 / 0 | 36 / 13 |
| Compact blob heuristic | 24 / 81 | 5 / 100 | 1 / 0 |
| CL009 polarity | 38 / 67 | 30 / 67 | 1 / 0 |
| Learned from one receive | 38 / 67 | 23 / 82 | 3 / 0 |
| Learned from three | 41 / 64 | 21 / 84 | 3 / 0 |
| Positive only | 40 / 65 | 30 / 75 | 0 / 0 |
| RGB with three-receive fallback | 89 / 16 | 48 / 57 | 36 / 13 |

Each view uses the same 105 new frame pairs from five other first receives. The higher rotation group contains 51 pairs. Across the two views the visible mask count fell from 92 to 50. The number with a candidate within eight pixels of the ball fell from 88 to 49. On the original camera, learning gained 12 and displaced nine polarity hits. On the changed camera it gained one and displaced ten. Both learned predictions were correct on only 16 common frames. Even when a near-ball candidate was available at higher rotation, the learner chose it on only 3/36 and 0/13. The fallback added three correct proposals and 57 errors on the changed camera.

The original half-width shift produced **zero updates**, so its zero detections tell us little. A supplementary control shuffled positive and negative labels inside each of the same 30 teaching frames. It kept exactly the same candidate subset and class counts, including the original exclusion band around the RGB estimate. Median hits were 36 and 24. Of 64 shuffles, 11 and 49 matched or exceeded the correctly labeled model. These are conditional checks on one small sample. Stop the readout and keep RGB. Avoid a claim about asynchronous sensors or live rally gains.

The original TT1057 extended assembly was rendered at 134° vertical field, including the bracket, with the CL179 shift applied to the second camera. Practice reproduced every CL009 RGB and event proposal and visible pixel count. 4,019 commands verified again. The comparison with CL179 changes position, orientation, supports and field of view together. Replay and scoring used 59.74 CPU seconds, plus 1.76 for the matched control.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Add render to the first command to regenerate the pairs on core 1
.venv/bin/python -m scripts.continual.visible_events
.venv/bin/python -m scripts.continual.event_shuffle
.venv/bin/python -m pytest -q tests/test_event_transfer.py
```
