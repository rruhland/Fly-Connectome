# CL1238 · The timing gain did not repeat on new setups

[Protocol](PROTOCOL.md) · [Player](../../scripts/continual/compact_transfer.cjs) · [Simulation](../../scripts/continual/compact_transfer.py) · [Independent checks](../../scripts/continual/compact_transfer_score.py) · [Results](results.json) · [Tests](../../tests/test_cue_play.py)

**Do not adopt the timing correction.** Updating both the timing and body estimates led to one four-hit run. It also produced fewer powered hits and more rapid reversals than the reference. Across all arms of the comparison the median stayed one.

Four new development installations in the same simulation family as [CL1236](../cl1236_cue_play/README.md). Vary camera delay and orientation, actuator and blade response, grip, lateral bias and drop height. The rebound changes between .695 and .805 after two drops, then returns after five. The grip and lateral bias change one drop later. A simulated operator follows the same initial camera advice. One held offer follows the eight supervised drops per installation. No qualifications on hardware or reserved environments.

| Controller | Powered second / 32 | Through third | Fourth touches after pair | Through fourth | Total powered | Best run |
|---|---:|---:|---:|---:|---:|---:|
| CL1232 fresh, no timing correction | 29 | 14 | 11 | 1 | 46 | 3 |
| Compact timing retained | 25 | 14 | 10 | 1 | 44 | 3 |
| Compact timing updating | 27 | 14 | 11 | 1 | 45 | 4 |
| Compact updating, joint response frozen after setup | 26 | 13 | 7 | 0 | 44 | 3 |

All conditions had one missed activation, no held activations and no sustained preparation warnings. All had two pairs on the four cold offers. With joint updates active there were eight pairs on the twelve restoration offers, nine on the lower rebound and five on the higher across all 32 releases. The sole powered fourth was on 123815. For the timing update the pitch references traveled an average 40 counts per joint between the third and fourth touches and the measured fourth speed was 78 mm/s. Only that variant also powered the fifth on that offer.

The timing update preserved the fixed timing model's earlier powered seconds, pairs and triple. Its net total gains by installation were 0, +1, −1, +1. The gain vanished outside the best installation. Compared with freezing the joint model after calibration, updates gained a net hit but displaced pair 123802 and powered second 123805. Against the uncorrected reference, updates lost powered seconds 123805 and 123829. Since the change is on later approaches, earlier losses on subsequent drops reflect differences carried through the session. Matched rapid turns rose from 2.66 to 3.12 per second. Jerk divided by speed was 688 vs 692 per second squared.

Run `python -m scripts.continual.native_batch compact_transfer 0 1 2 3` then `python -m scripts.continual.compact_transfer_score`. Python CPU 808.89 s generation and 221.54 s verification, excluding Node and an initial 3.63 s wall-time startup failure before the comparison header was passed during calibration.
