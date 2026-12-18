# CL494 · Preserve stereo until the next position write

[Plan](PROTOCOL.md) · [Controller adapter](../../scripts/continual/deferred_read.py) · [Grading](../../scripts/continual/deferred_read_score.py) · [Evidence](results.json) · [Test](../../tests/test_shadow_control.py)

The motor updates at 60 Hz. The actuator receives a position only on even ticks, at 30 Hz. CL460 used a paired camera packet on an odd tick when the arm could not send a command. CL493 chose a noisier monocular input when the wrist view would miss that intermediate deadline. Here skip the odd motor call. At the next write, consume the delayed packet with the stored earlier joint reading, then use the new reading and compute the actual write. The earlier physical output remains zero. No future observation reaches an earlier command. The motor still receives every internal 60 Hz transition.

| First drop under 66.7 ms delivery | Center | Combined change |
|---|---:|---:|
| Updating from table | 8 | 3 |
| Frozen from table | 8 | 3 |
| Cold inverse | 4 | 4 |
| CL493 updating with monocular fallback | 5 | 1 |

All six physical command tapes, events, scores and frame hashes exactly matched [CL460](../cl460_six_seconds/README.md) with each recorded camera packet shifted by one tick. The final unused packet can fall after termination. The independent second simulation reissued all writes against the same recorded inputs. Keep deferred computation for testing. No improvement from continued inverse adaptation. Three flights in the hard case still tie stationary and trail cold. The learned transfer is limited.

At the slow end of the CL493 delivery model, 16.67 ms stagger plus 35 ms transport, 2.25 ms detection and .5 ms geometry leave 12.25 ms before the 66.67 ms exchange. This is the margin for the optical input only. The simulated actuator applies the issued request at the even tick with no additional wall-clock cost. The online even-tick motor p99 was 2.63 and 1.49 ms. A frozen motor call peaked at 24.62 ms. Any physical interface needs independent timing, registration, loss-of-vision handling and hardware stopping tests. A delayed reading must retain its real exposure timestamp even when processed at a subsequent write. The old shadow expiry check has not been integrated with this adapter.

Use CL460 settings. Run `python -m scripts.continual.native_batch deferred_read 0 1` then `python -m scripts.continual.deferred_read_score`. Primary, 120.82 worker CPU seconds in 89.35 seconds elapsed.
