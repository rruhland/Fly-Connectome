# CL1286 · Recover missing ball observations on real records

[Protocol](PROTOCOL.md) · [Reader](../../scripts/continual/ball_gap.py) · [Score](../../scripts/continual/ball_gap_score.py) · [Usage](../../docs/reconstruction/BOUNCE_CHECKS.md#check-interrupted-tracks) · [Tests](../../tests/test_camera_gaps.py) · [Results](results.json)

Train on CL1251 simulation, then use only preceding visible marks and the current host stamp to estimate the current relative ball position. Learn a correction to linear extrapolation conditioned on travel time, previous velocity, vertical gap and possible crossing. No gradients. Discard estimates beyond 120 ms. Only delivered and unmasked measurements teach the tracker. Test two consecutive obscured marks in every seven. Actual gaps have no score.

Mean absolute lateral / vertical error in held ball radii. The public Desk 65 sample comprises eight previously examined recordings. The two simulated panels share layouts.

| Stream | Scored / hidden | Hold | Linear | Frozen | Reset | Online | Cold |
|---|---:|---:|---:|---:|---:|---:|---:|
| Desk first | 8/8 | .345 / 1.277 | .164 / .594 | .101 / 1.123 | .166 / .617 | .166 / .617 | .228 / .594 |
| Desk later | 44/46 | .362 / 1.519 | .360 / 1.886 | .309 / 1.978 | .354 / 1.197 | .194 / 1.059 | .204 / .971 |
| CL1253 later | 244/268 | .187 / 1.461 | .113 / 1.358 | .116 / .588 | .112 / .589 | .126 / .660 | .120 / .742 |
| CL1272 later | 257/280 | .184 / 1.479 | .105 / 1.287 | .108 / .569 | .107 / .579 | .115 / .674 | .111 / .753 |

Later recorded lateral error improved over both frozen and reset on all seven drops. Height beat reset on only two. Removing the largest gain reversed the height benefit, and the cold model performed better vertically. Above 50 ms the carried vertical error was 1.406 vs 1.333 reset. Both simulated comparisons favored retaining the prior over continual updating. Do not infer a universal need for transferred knowledge or feed estimated positions back as training labels. [CL1287](../cl1287_axis_trust/README.md) checks mask choice.

Run `python -m scripts.continual.ball_gap_score` with the archived real-bouncing object available in Git. CPU 2.88 seconds. No new physical trial.
