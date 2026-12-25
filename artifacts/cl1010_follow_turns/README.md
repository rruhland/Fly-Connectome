# CL1010 · The motion difference persisted through follow-through

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/follow_turns.py) · [Scoring](../../scripts/continual/follow_turns_score.py) · [Results](results.json)

**Earlier motion shifted some turns into the approach. It also increased rapid reversals over the extended movement.** Keep [CL1002](../cl1002_early_phase/README.md)'s decision. Reissued the same three actions at each of the 732 native table opportunities. Verified nominal legality, pre-contact reversal counts and jerk per speed. Extended to the last common finite observation through command 46. There were at least five additional samples in 684 cases and the full window in 596. Count every case.

| Measured movement | Adjacent turns | Turns across quiet intervals | Additional turns on same joint | Within six cycles | Mean jerk/speed |
|---|---:|---:|---:|---:|---:|
| Unchanged approach | 310 | 365 | 18 | 12 | 419 |
| Early carry approach | 557 | 661 | 18 | 12 | 435 |
| Current prefix approach | 563 | 666 | 23 | 17 | 431 |
| Unchanged extended | 2,999 | 4,384 | 2,305 | 1,966 | 648 |
| Early carry extended | 3,358 | 4,913 | 2,731 | 2,388 | 675 |
| Current prefix extended | 3,358 | 4,903 | 2,708 | 2,367 | 675 |

The first column counts adjacent speeds with opposite signs and both above .06 rad/s in magnitude. The next retains direction across smaller velocities. Repeated turns exclude the first per joint and stroke. Rapid turns use successive changes on that joint within 100 ms. During approach, 225 of the additional 296 turns involved wrist flex. Repeated turns were unchanged. The extended effect was different. Rapid changes increased by 21.5% overall. The table below uses the same extended windows.

| Drive | Unchanged rapid | Early carry rapid | Current prefix rapid |
|---|---:|---:|---:|
| Stock | 454 | 462 | 457 |
| 75%, one tick late | 621 | 675 | 686 |
| Stock, three ticks late | 346 | 575 | 559 |
| 90%, two ticks late | 545 | 676 | 665 |

These are movements under the continuation of the direct stroke proposal. The test omits normal game recovery. Different contacts can also alter later joint velocities. No inference about the cause of vibration on hardware or full rally results.

Use CL914 dependencies. Run `python -m scripts.continual.native_batch follow_turns 0 1 2 3` and `python -m scripts.continual.follow_turns_score`. Recorded CPU 84.17 s.
