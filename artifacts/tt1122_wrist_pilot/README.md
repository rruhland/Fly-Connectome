# A more accurate impact fit missed the live threshold

The [TT1121 joint fit](../../scripts/experimental/tt1121_wrist_rebound.py) combined apparent size and moving rays before and after a table impact. It used a prior from older stereo trajectories. On the [same recorded commands](matched.json) it covered all 116 and 192 incoming ticks on TT1051 and TT1052. Velocity errors at the 90th percentile fell to 0.234 and 0.193 m/s.

In the [six live starts](live.json.gz) the score fell to eight of twelve returns from nine, with four successful openings versus five. This version stopped here. The [next experiment](../tt1123_wrist_phase/README.md) calibrated descent bias and changed how the tracker extrapolates between exposures. Both remain historical development tests.

[Protocol](protocol.json) · [Scores](summary.json) · [Independent command replay](../tt1124_wrist_transfer/replay.json) · [Comparison](../tt1124_wrist_transfer/README.md)
