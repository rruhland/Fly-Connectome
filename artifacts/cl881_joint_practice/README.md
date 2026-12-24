# CL881 · Two stable variants on the same opening

[Protocol](PROTOCOL.md) · [Movement practice](../../scripts/continual/joint_practice.py) · [Cross-validation](../../scripts/continual/joint_practice_score.py) · [Results](results.json) · [Tests](../../tests/test_racket_drive.py)

On each of 24 [CL880](../cl880_racket_drive/README.md) openings with medium damping, try the original and 32 coordinated variations. Draw stratified combinations of phase (within ±2.5 ticks) and gain (.7 to 2.8) independently for shoulder with elbow and wrist pitch. Blend smoothly around the forecast with pan, roll and the first four commands preserved. This changes the execution of an acquired rolling movement. The confirmed baseline matched CL880 in joint positions and awards.

On each fold hold out six consecutive launches. Select a single variant by most nominal legal results on the other 18, preferring smaller absolute changes in pitch commands for ties. Assess height robustness only after selection. Shuffle independently within each practice arrival for the control.

| Selection | Legal / 24 | Stable / 24 | Opening turns | Speed °/s | Jerk / speed s⁻² |
|---|---:|---:|---:|---:|---:|
| Original | 0 | 0 | 36 | 124.7 | 803 |
| Practice | 2 | 0 | 29 | 138.2 | 756 |
| Shuffled | 0 | 0 | 31 | 135.1 | 751 |

The average uniformly random variation gave one legal return. Variants 9 and 24 were chosen in two folds each. They gained a nominal win in each half. No held-out winner survived ±1 mm. Even knowing all outcomes would allow only eight nominally successful launches and one stable launch. Two stable branches were both on that same launch. Stop this form of practice. The first 500 ms motion figures cover the measured joints. More speed and fewer turns did not solve the underlying challenge. No real-arm or full game claim.

Run `python -m scripts.continual.native_batch joint_practice 0 1 2 3`, then `python -m scripts.continual.joint_practice_score` with CL880 dependencies in a disposable checkout. Recorded CPU 52.92 s.
