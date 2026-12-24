# CL880 · A change in paddle damping removed 68 returns

[Protocol](PROTOCOL.md) · [Simulated intervention](../../scripts/continual/racket_drive.py) · [Audit](../../scripts/continual/racket_drive_score.py) · [Results](results.json) · [Tests](../../tests/test_racket_drive.py)

Apply [TT6](../../scripts/experimental/tt6_racket.py)'s stock and medium learner paddle damping (25 and 135) to the 93 CL510 native states at the cue. Only the near paddle changes. The ball and opponent are fixed up to this point. Identical original commands produced 88 contacts under each condition. The median paired change in forward and upward exit speeds was −1.17 and −.57 m/s. This is a strong stress test. There is no evidence that the user's real paddle behaves this way.

Test whether [CL346](../../scripts/continual/local_effects.py)'s learned body map and local lever can offset that loss. Keep the original movement through the rolling observation at four ticks. Command a smooth reference change along the estimated normal with a requested peak speed change of ±.4 m/s, crossing the original movement three ticks before forecast. Preserve command and joint limits. These are diagnostic branches with supplied forecast and movement, evaluated in native physics. No contact information or material label enters command generation.

| Response | Request | Contact | Legal | Stable | Saved / lost |
|---|---|---:|---:|---:|---:|
| Stock | Original | 88 | 69 | 64 | — |
| Stock | Positive | 89 | 64 | 54 | 2 / 7 |
| Stock | Negative | 88 | 64 | 55 | 1 / 6 |
| Medium | Original | 88 | 1 | 1 | — |
| Medium | Positive | 89 | 5 | 1 | 4 / 0 |
| Medium | Negative | 88 | 3 | 0 | 2 / 0 |

**Reject the local correction.** Among the 88 arrivals with measurable exits under all three movements in medium, positive changed median paired forward speed by −.062 m/s and upward by +.076 m/s. The request had limited influence in the desired direction. The four extra nominal wins split three and one across halves. Stable play, requiring both ±1 mm initial height tests, did not improve. The independent command tape engine verified legal events, approach, exit and landing. All original stock awards reproduced CL658. See [CL882](../cl882_impact_recall/README.md) for actual camera evidence on the opening subset.

Use the CL658 environment in a disposable checkout. Successful simulations and scoring used 66.16 recorded CPU s. The independent optical_lesson review suggested this test of hidden damping and movement authority.

```sh
python -m scripts.continual.native_batch racket_drive 0 1 2 3
python -m scripts.continual.racket_drive_score
```
