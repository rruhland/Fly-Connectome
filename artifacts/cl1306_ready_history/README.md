# CL1306 · Learn from the first rebound when activation comes late

[Download revised offline reader](ready-history.zip) · [Instructions](START.md) · [Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/ready_history.py) · [Evaluation](../../scripts/continual/ready_history_score.py) · [Tests](../../tests/test_ready_history.py) · [Results](results.json)

When the camera is late, a ball can reach the paddle almost exactly at activation. The [original reader](../cl1300_ready_feedback/README.md) discarded earlier joint samples before estimating paddle speed. If the estimate needed those samples, it could silently credit a later rebound. On 129603 this taught a ratio of .806 instead of .720. This matters because the next attempt relies on the previous lesson.

The revision retains up to 250 ms of already recorded encoder readings preceding activation. A measured sample on each side of the inferred crossing is needed for the velocity estimate. If that history is missing or disjoint, skip the lesson without discarding the opening forecast. The joint measurement after a crossing can only teach subsequent attempts. No commands are sent. The ZIP works with Python 3.10 or later without other packages.

### Conditional replay accuracy

Both readers start each simulated session with .55 and learn their own rebound ratios. Use the delay that was available to the controller at each start. This is an input to the comparison. The standalone CLI accepts one independently supplied delay in ms per invocation. It cannot recover a varying delay from the numeric files alone.

| Saved player | Original matches | Revised matches | Absolute difference from player forecast in ms, original → revised |
|---|---:|---:|---:|
| CL1296 online | 143/143 | 143/143 | .036 → .036 |
| CL1305 lens memory | 95/108 | 108/108 | 6.00 → .049 |
| CL1305 startup | 102/113 | 113/113 | 3.02 → .025 |

Each match requires all three pitch values to agree on a full-weight short-expert tick after the player's absolute limits. Replays use recorded previous commands. They omit the full controller, release logic and motion checks. The 96 simulated histories reuse development setups. No real Ready JSON was available.

With a default 40 ms assumption the readers tie on every panel at 99/143, 78/108 and 64/113. Matching the controller more closely does not guarantee better prediction of physical arrival. In CL1305 startup the mean absolute difference from simulated second contact increased from 31.13 to 32.19 ms. In the lens condition it barely changed, 28.83 to 28.80 ms. Neither comparison changes any movement.

Run `python -m scripts.continual.ready_history_score` to rebuild the ZIP and comparisons. CPU 1.73 s.
