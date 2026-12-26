# CL1488 · Measure racket tilt during table play

[Protocol](PROTOCOL.md) · [Estimator and trials](../../scripts/continual/ready_normal.py) · [Results](results.json) · [Independent replay](REPLAY.md) · [Tests](../../tests/test_impact_frame.py)

**Mean absolute error fell from 1.095° after the first attempt to .202° after four.** Thirteen of 16 attempts gave measurements. [CL1487](../cl1487_shaft_impulse/README.md) left two equally plausible normal directions. Require the face to point upward in the nominal Ready posture. The first five joint positions of the first CL372 episode, before any ball detection, gave a vertical projection of −.99999926. Choose the opposite normal for all tilt estimates. No change to the original fit or timing. Retrospectively the four CL373 medians then become +.104, −.089, −.064, +.080 rad with targets +.100, −.100, −.075, +.075. These informed the correction.

## Four new rotations

Use the first 16 previously used CL909 starts in order, four per new installation. The standard assisted forecaster, direct motor and evolving optical correction still take the opening. Replay the public camera packets and joint readings causally to measure tilt after each stroke. Start at zero when missing and retain the median of up to three most recent readable strokes. No tilt information influences these shots.

| Installed pitch | Readable | After attempt one | Last readable | Final median |
|---|---:|---:|---:|---:|
| −1.50° | 4/4 | −1.716° | −1.961° | −1.766° |
| +4.25° | 3/4 | +3.861° | +5.092° | +4.147° |
| +2.25° | 3/4 | +2.274° | +2.257° | +2.257° |
| −3.75° | 3/4 | 0° missing | −3.320° | −3.320° |

Mean absolute error was .435° for last readable and 1.063° for fixed 3° with the inferred sign. All four signs passed the screen. Three of four medians yield the same quantized preparation as the last readable estimate. [Native replay](REPLAY.md) independently reproduced 16 legal opening replies, 2,079 reads and 200 events. No streak measurement. The method assumes known arm topology, nominal upward posture, processed 60 Hz ball observations and an unchanged blade center. It still needs actual table contacts. Real phone or desk video and an arbitrary taped racket may violate those assumptions.

[CL1489](../cl1489_pitch_bridge/README.md) and [CL1490](../cl1490_same_handle/README.md) test whether the result improves play. With the native EGL environment and one numerical thread, regenerate in a disposable checkout with only this study's generated files absent. Study and independent replay used 95.44 and 70.10 CPU seconds.

```sh
python -m scripts.continual.native_batch ready_normal 0 1 2 3
python -m scripts.continual.ready_normal
python -m scripts.continual.ready_normal_replay
```
