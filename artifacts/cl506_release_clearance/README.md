# CL506 · First impact near the handle

[Plan](PROTOCOL.md) · [Evaluator](../../scripts/continual/release_clearance.py) · [Results](results.json) · [Tests](../../tests/test_scatter.py)

Replayed the release and first impact events of all eight [CL505](../cl505_scatter/README.md) stationary controls exactly without rendering. The initial verifier compared in-memory tuples to lists from JSON. Normalizing through JSON before the comparison resolved this without numeric tolerance. For each simulated load, test 113 locations on an 8 mm lattice within 48 mm of the fixture center, with zero drift or outward motion. The center is repeated. Every run used zero commands. This grades the first contact only.

| Release radius up to | Locations per setting | Handle hits at 0 mm/s | Handle hits at 64 mm/s |
|---|---:|---:|---:|
| 16 mm | 13 | 0 | 0 |
| 24 mm | 29 | 0 | 1 |
| 32 mm | 49 | 1 | 4 |
| 40 mm | 81 | 2 | 7 |
| 48 mm | 113 | 6 | 10 |

Both loads gave the same classification at every point. All remaining contacts were on the blade. Along the direction toward the handle, the first sampled handle contact was 32 mm from center for vertical release and 24 mm with drift. The simulated fixture center differs slightly from the actual moving blade center. The blade outline alone can overstate usable area. These sample counts do not define probabilities, a clearance guarantee or a safe radius for a physical device. Independently measure and test the actual attachment with the arm supported and unpowered after permission. Keep the real first release record separate.

After CL505 run `python -m scripts.continual.release_clearance`. Primary, 452 simulated releases, 23.15 CPU seconds.
