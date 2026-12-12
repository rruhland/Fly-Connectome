# Immediate transfer after changing the paddle mount

[Plan](protocol.json) · [Results](summary.json) · [Player and scorer](../../scripts/experimental/tt1090_clear_switch.py) · [Special contact audit](../../scripts/experimental/tt1091_simultaneous_contact.py)

The blade sits 6 mm farther along its handle. [TT1064](../tt1064_clear_grasp/README.md) checks that the weld, handle, blade shape and mass stay fixed as the combined mass distribution changes. The TT1069 player from [TT1071](../tt1071_unseen_switch/summary.json) gets the original table tennis models at every release, no bounce practice data, no physics labels and no fitted updates from any earlier drop. It learns within each drop. Both physics settings were previously studied. All three release seeds are new and matched across conditions. The first duration limit is 40 seconds and the others are seven seconds. A plus sign means that the ball remained in play at the limit.

| Camera | Equipment | First | Second | Third | Survived seven seconds |
|---|---|---:|---:|---:|---:|
| Wrist only | Worn | 127+ | 22+ | 5 | 2/3 |
| Wrist only | Stiff | 141+ | 24+ | 24+ | 3/3 |
| Wrist and external | Worn | 129+ | 22+ | 22+ | 3/3 |
| Wrist and external | Stiff | 140+ | 24+ | 24+ | 3/3 |

All **704** awards matched independent flight counts during native command reissue. The smallest blade-to-gripper gap was **2.516 mm** and other checked clearances were at least 18.60 mm. The camera histories are archived. The physical audit does not rerender RGB. No task success on real hardware can be inferred from these simulations alone.

The third worn wrist drop ended on simultaneous contact with the handle and the blade. The native referee recorded a terminal handle drop and no additional award. The independent audit initially counted one more physical blade contact than the event list and stopped. [TT1091](../../scripts/experimental/tt1091_simultaneous_contact.py) verifies both collisions at the same solver step, verifies every earlier contact time and requires every award to precede the terminal step. The [extra physical contact](audit-worn-wrist-2.json.gz) is recorded separately. No change to actions, final score or assignments was made.

To reproduce on a clean enrollment use the pinned protocol with `python -m scripts.experimental.tt1091_simultaneous_contact wrist`, then the same command with `hybrid`, then `python -m scripts.experimental.tt1090_clear_switch report`. Running with existing records reuses their digests.
