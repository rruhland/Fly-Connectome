# A compiled clearance pass matched but barely reduced verification time

Reissue [TT783](../tt783_cross_roster/README.md) game 9 from the two assigned serves, including a real opponent miss and a continuation. Use the ordinary articulated CAD model and its exact list of 608 pairs. Compare the ordinary reader to a compiled loop using the conservative expanded mesh and primitive bounds already present in TT29. For each native position and final state, check the entire ordered sequence of pair names and distances within the 25 mm horizon. Compare the actual score, action, placement and event digests to the record. This experiment did not alter the physical trajectory.

**All 6,999 samples matched exactly** with MuJoCo 3.17.0. The original distance queries used 7.03 CPU seconds, the compiled path 6.29. The 1.12× speedup missed the required 2×. Keep the original reader. The whole parity test including both readers and initialization used 24.0 CPU seconds.

[Protocol](protocol.json) · [Replay results](summary.json) · [Runner](../../scripts/experimental/tt784_clearance.py) · [Pair loop](../../scripts/experimental/tt784_court_pairs.cpp). Run `python -m scripts.experimental.tt784_clearance run`.
