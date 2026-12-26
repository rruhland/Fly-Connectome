# CL1233 · Review repeated passive drops in one video

[Try the recording](session.mp4) · [Instructions](../../docs/reconstruction/BOUNCE_CHECKS.md#review-repeated-drops-in-one-recording) · [Tool](../../scripts/continual/drop_session.py) · [Protocol](PROTOCOL.md) · [Study](../../scripts/continual/drop_session_score.py) · [Results](results.json) · [Tests](../../tests/test_drop_session.py)

**One saved side video is enough for several estimates.** Require a new steady five-frame hold above the paddle, issue expected rebound heights from earlier trials, then follow the ball through the first visible low and peak. The [peak estimator](../cl1225_passive_view/README.md) updates the history only when it receives a complete flight. The tool reports skipped descents and zero-based frame numbers. A wrist video can supply a separate visibility count. No synchronized wrist measurements, active controller or motor connection. Only use recordings independently known to have a still paddle and camera.

```sh
python -m scripts.continual.drop_session artifacts/cl1233_drop_session/session.mp4
```

## Check on simulated camera streams

Eight new simulated camera setups, 25–40 fps. Each stream joins rendered segments separated by empty views. One hold, four drops with a response change halfway through, one interrupted attempt with the ball missing at impact and one off-paddle miss. The detector received the stream without trial boundaries. Each of 32 successful rebounds had one estimate within its own segment. No update on the 24 negative segments. Median absolute error .016 against simulated vertical speed ratio.

| Mean absolute peak error in ball radii | Initial model | Latest observation | All previous |
|---|---:|---:|---:|
| First drop | 1.10 | 1.10 | 1.10 |
| Second drop | .99 | .08 | .08 |
| First after change | .95 | 1.77 | 1.82 |
| Second after change | 1.02 | .08 | 1.25 |

The compressed example had six descents and four accepted estimates. The third descent lost tracking. The fourth showed a different rebound. The fifth used the new information to estimate a peak 6.55 radii above apparent contact, with 6.51 observed. The sixth left the paddle area. Processing the whole video does not require pre-cut clips. Real pickup, reflections, spin, camera movement and blade settling remain unverified. A drop without a visible hold can go uncounted. [CL1230](../cl1230_partial_view/README.md) handles that case one clip at a time. [CL1226](../cl1226_passive_challenge/README.md) shows why these estimates cannot identify whether the arm stayed stationary.

Reproduce with `python -m scripts.continual.drop_session_score` and FFmpeg. Python CPU 41.29 s excluding FFmpeg.
