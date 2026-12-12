# Strictly fixed gravity during delayed vision

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt1112_strict_frozen.py)

[TT1094](../tt1094_sparse_controls/README.md) restored the gravity estimate after each update. On the sixth sighting of a flight it could still use a newly fitted gravity in the same control. A comparison of start and end states misses this error. TT1112 prevents even a temporary write once the initial gravitational acceleration is set. Tracking the ongoing flight from new frames remains enabled.

Replay on the same eight wrist-only drops yielded **18, 21, 22+, 22+** on worn and **21+, 21+, 21+, 21+** on stiff. A plus means survival at seven seconds. Native reissue verified all 167 awards. Six survivals exceed the original partial freeze at four and the capture-time corrected online controller at two. The online condition still beat the cold baseline on every count. These data give no support for an advantage of adaptation over a fixed table tennis estimate on this delayed camera.
