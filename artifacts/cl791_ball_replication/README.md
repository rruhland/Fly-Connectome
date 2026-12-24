# CL791 · Timing improved on repeats, but only two of eight histories gained through fourth

[Protocol](PROTOCOL.md) · [Fresh histories](../../scripts/continual/ball_replication.py) · [Scoring](../../scripts/continual/ball_replication_score.py) · [Results](results.json)

**Stop this motor change.** On 48 repeats the [CL789](../cl789_repeated_ball/README.md) memory saved four active pairs with no lost pair, two gains on each view. It gained three and displaced one sequence through fourth. The net by history was +1, 0, 0, +2, 0, 0, 0, −1. Leaving out the strongest history erased the improvement. The registered requirement was six net gains across at least four improving histories. This is the independent result before pooling with the pilot.

| Original → carry | Median absolute error, ms | Active 2+3 | Active 2–4 | Active hits | 140–180 mm | Zero active | Near Ready |
|---|---:|---:|---:|---:|---:|---:|---:|
| First eight | 23.8 | 5 | 4 | 26 | 7 | 0 | 2 |
| Surprise 16 | 24.3 → 52.2 | 9 → 8 | 7 → 7 | 39 → 38 | 19 → 23 | 4 → 4 | 3 → 2 |
| Repeat 48 | 24.8 → 8.4 | 30 → 34 | 21 → 23 | 127 → 134 | 73 → 72 | 8 → 4 | 11 → 10 |
| .70 repeats, 24 | 33.5 → 7.6 | 7 → 11 | 0 → 2 | 23 → 34 | 0 → 0 | 8 → 4 | 10 → 10 |
| .84 repeats, 24 | 19.5 → 11.1 | 23 → 23 | 21 → 21 | 104 → 100 | 73 → 72 | 0 → 0 | 1 → 0 |
| Restored block, 24 | 27.0 → 16.8 | 14 → 16 | 10 → 11 | 57 → 61 | 31 → 38 | 5 → 4 | 4 → 6 |
| All 72 | 24.8 → 14.0 | 44 → 47 | 32 → 34 | 192 → 198 | 99 → 102 | 12 → 8 | 16 → 14 |

The restored block includes the second surprise and two repeats. There was one displaced pair on a surprise. All 72 drops had an activation with no early motion, a provisional deadline, second contact and a later optical lesson. All eight first traces were identical. The 64 later offers used the preceding observation. Compare each deadline against its own actual contact. See [CL792](../cl792_transfer_clock/README.md) for fixed-contact comparisons. No law or change label was available to the controller.

Each of four rig combinations was tested on both orders with fresh releases and rearranged settling signs. Across all drops measured reversals per moving second rose from 15.61 to 16.07, jerk per speed fell from 703 to 661 s⁻², and median post-expiry travel increased from 1.20° to 1.37°. On repeats those three measures changed from 15.64 to 16.25, 703 to 642 and 1.15° to 1.40°. At two seconds there were 36 settled, four edge and 32 still open on original vs 33, six and 33 on carry. The increase in path after the final command matters even when jerk falls.

Use the CL789 conditions and limitations. Two assumed camera setups, one passive opening contact, simulated tool priors and no waiting-only, hardware or active table trials. About 522.32 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.ball_replication
python -m scripts.continual.ball_replication_score
python -m pytest -q tests/test_ball_replication.py
```
