# CL1391 · A smaller benefit on fresh releases

[Protocol](PROTOCOL.md) · [Setups](../../scripts/continual/local_rooms.py) · [Verification](../../scripts/continual/local_rooms_score.py) · [Results](results.json)

Keep the [CL1389 local and frozen pitch motors](../cl1389_local_pitch/README.md) with four new development histories. Change placement, side camera ages (31–56 ms), wrist mounting and timing, grip angle, drop height, drift and spin. Swap between constant .57 and .67 restitution for drops 3–5 and change grip for 4–6. No history crosses setups. Both motors still receive the same physical preparation and other online corrections. Independently verified the camera and motion histories, pitch receipts, body profiles and identical first trials.

| 32 offers each | Powered seconds | Also third | Total | First offers | Material changes | Other repeats | Last two per room |
|---|---|---|---|---|---|---|---|
| Local | 23 | 2 | 25 | 3 | 6 | 16 | 7 |
| Frozen | 22 | 2 | 24 | 3 | 5 | 16 | 7 |

The last column overlaps repeats. One missed activation on the first offer of room four, 139128. Zero starts on the four holds, no sustained warnings or powered triples. Median one. Local gained one on 139106 with upward speed .213 m/s vs .195 and a 45.58 vs 44.02 mm rise on restoration to .57. No displaced wins under the registered requirement of greater than .05 m/s paddle speed and at least 45 mm rise after initial contact. The gain is sensitive to the scoring boundary. See [CL1393](../cl1393_lift_margin/README.md) before drawing a conclusion.

Over 25.03 matched seconds, local had more rapid measured reversals, 1.558 vs 1.438/s. Median measured speed 14.96 vs 15.41 degrees/s and jerk per speed 612 vs 607. Issued rapid reversals 2.56 vs 3.20/s at 24.00 vs 26.41 degrees/s. Median path during the 133 ms after expiry .892 vs .868 degrees. The first panel's reversal reduction did not replicate. On synthetic Ready exports the first 600 ms gave all 543 proposals in both cases. Local matched 437 receipts directly and 540 after independent clipping. Frozen matched 492 and 543.

Run `python -m scripts.continual.native_batch local_rooms 0 1 2 3`, repeat for 4–7. Run `python -m scripts.continual.local_rooms_score local`, then repeat for `frozen`, then without arguments. CPU 472.11 seconds generation plus 164.38 verification excluding external processes.
