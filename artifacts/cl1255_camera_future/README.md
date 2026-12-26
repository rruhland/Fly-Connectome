# CL1255 · Simulator experience plus updates helped on saved real images

[Protocol](PROTOCOL.md) · [Offline review](../../docs/reconstruction/BOUNCE_CHECKS.md#check-how-visual-experience-carries-across-drops) · [Learner](../../scripts/continual/camera_future.py) · [Score](../../scripts/continual/camera_future_score.py) · [Weights](weights.json) · [Tests](../../tests/test_camera_future.py) · [Results](results.json)

Predict the lateral separation and vertical gap of the ball and paddle 100 ms after a read, by host frame stamp. Fit a two-output linear correction to extrapolated motion from three side marks. Start from 858 graded examples in CL1251 online. Learn on every eligible delayed label. No motor input, outcomes, simulator state or physical contact times. Incomplete tracks do not provide a zero target. Future marks are matched once within 20 ms of the intended time.

Mean absolute errors in held ball radii, lateral / vertical. Simulated rooms start separately. Desk 65 is one chronological stream of eight previously examined real recordings. Reset starts from simulation each drop. Cold uses online learning without simulator examples.

| Stream | Graded / issued | Linear | Cold | Frozen | Reset | Online |
|---|---:|---:|---:|---:|---:|---:|
| Simulation first | 78/93 | .31 / 4.88 | .31 / 3.52 | .26 / 1.06 | .26 / 1.13 | .26 / 1.13 |
| Simulation later | 707/842 | .33 / 4.47 | .31 / 1.34 | .28 / 1.03 | .29 / 1.07 | .29 / 1.08 |
| Desk first | 23/27 | .90 / 2.65 | 1.00 / 2.76 | .83 / 1.74 | .90 / 1.55 | .90 / 1.55 |
| Desk later | 115/148 | .77 / 3.34 | .51 / 1.83 | .73 / 2.19 | .76 / 1.80 | .47 / 1.57 |

On the seven later recordings carrying experience cut lateral error 36% and vertical error 29% vs frozen and 39% and 13% vs reset. Lateral improved on all seven and vertical on five vs both controls. Gains remained after removing the best activation. On the first recording the unchanged last position was competitive vertically (1.52). Later simulated performance favored the frozen predictor. Visibility determines which windows can be graded. Errors overlap in time and do not imply the same gains in play. [CL1256](../cl1256_camera_return/README.md) checks the useful moments and forgetting.

Run `python -m scripts.continual.camera_future_score` with the archived real-bouncing commit available in Git. The local review needs only NumPy and Python. Python CPU 2.09 s.
