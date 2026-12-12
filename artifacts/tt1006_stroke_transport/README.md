# Adapting a demonstrated swing to a new flight

[Design](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt1006_stroke_transport.py)

For each of [53 unfamiliar arrivals](../tt1005_stroke_observations/README.md), use the camera at control six to estimate the time, position and velocity at the receiving plane. Align the demonstrated swings to that clock. Estimate the typical change in paddle direction with incoming flight from paid demonstrations. The TT395 camera calibration maps each demonstrated arm posture to a paddle pose. Its local derivative gives a joint translation and a timing change that approximately preserve where the ball meets the paddle.

| Direct feedback drive | Legal of 53 | Native faults saved | Native wins lost |
|---|---:|---:|---:|
| Nearest aligned demonstration | 28 | 5 | 7 |
| Mean after time alignment | 29 | 7 | 8 |
| Local affine fit after time alignment | 30 | 6 | 6 |
| Translate the swing | 29 | 6 | 7 |
| Also change paddle direction | 29 | 6 | 7 |
| Affine fit after both changes | 30 | 6 | 6 |

The native prior earned 30. No representation gained four with at most three losses. All six together found a legal response to nine of the 23 earlier faults, with hindsight. The practice scorer's original drive reproduced 52 of 53 labels. None of these are full games.

Run `python -m scripts.experimental.tt1006_stroke_transport run`. [TT1007](../tt1007_conditional_swing/README.md) tests how much the arm's current posture matters.
