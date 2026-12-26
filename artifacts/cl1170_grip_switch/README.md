# CL1170 · What happens when the paddle moves in the gripper?

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/remount_play.py) · [Ready](../../scripts/continual/remount_play.cjs) · [Replay](../../scripts/continual/remount_play_score.py) · [Results](results.json) · [Tests](../../tests/test_remount_play.py)

**The learner recognized a change it could only partly compensate for.** On the eight first releases after a remount or restoration, grip estimated the mounting angle within 0.83° on average. The commanded reference still left 4.00° of mean absolute pitch error. These errors compare against the simulated mounting angle, never given to the controller. They exclude actual actuator lag and blade flex. Only two of those eight drops yielded a powered hit.

Four installations, eight releases and one held descent each. Carry continuous joint and visual history throughout each setup. Change grip by about 10–11° on drop four and restore it on seven. Change release bias on three and eight and side-camera age on two and six. Rebound levels .54, .61, .71 and .79 and heights 225 and 265 mm, balanced across setups. Use the table-derived motor prior and a pooled optical prior from earlier simulated bouncing. Every release started, no held descent activated. One trajectory per controller was still open after the two-second observation. Count only observed hits. A powered hit needs upward speed over 50 mm/s and rise of at least 45 mm.

| 32 releases | Angle error ° | Second contacts | Powered seconds | Pairs | Powered hits | Median / best | Preparation flags |
|---|---:|---:|---:|---:|---:|---:|---:|
| Wide, 18 counts | .92 | 26 | 17 | 4 | 26 | 1 / 5 | 0 |
| Grip, 26 counts | .97 | 25 | 15 | 3 | 20 | 0 / 4 | 6 |
| Anchor, 26 without flight associations | 2.74 | 22 | 12 | 0 | 12 | 0 / 1 | 3 |
| Startup, 26 with joint response frozen after preparation | .88 | 25 | 15 | 3 | 20 | 0 / 4 | 5 |

| Powered hits | First four offers across setups | Next eight | After remount, four | Next eight | After restoration, four | Final four |
|---|---:|---:|---:|---:|---:|---:|
| Wide | 2 | 12 | 1 | 6 | 2 | 3 |
| Grip | 2 | 6 | 1 | 7 | 1 | 3 |
| Anchor | 2 | 3 | 1 | 4 | 0 | 2 |
| Startup | 2 | 7 | 1 | 7 | 0 | 3 |

Grip gained +3, +3, +1, +1 hits across installations vs anchor. With joint updates it lost a powered second on 117003 and gained one on 117034 vs startup. Wide beat grip by six hits and had no flags. Grip lost both wide triples and gained a different one. The first traces for wide, grip and anchor matched. None lifted any of the eight weakest drops. Keep wide as the comparison. [CL1171](../cl1171_turn_events/README.md) examines turn timing. [CL1172](../cl1172_alignment_share/README.md) checks the reference error. [CL1173](../cl1173_quiet_gap/README.md) tests a movement change.

## Two corrections before completing the histories

The original preparation assumed 45 counts of travel were possible over 30 exchanges. A lagging joint can reduce the command to one count per exchange. Three of four incomplete pilot histories exhausted their return time. Bound travel by 30 on every axis and reuse the [CL1155](../cl1155_pose_room/README.md) fallback if the equal-pitch interval is empty. Preserved the original 30 exchanges, lead rule and maximum speed. All four controllers completed every preparation. This guarantees command reach in the tested envelope, without guaranteeing physical settling or hand clearance.

The fourth pilot history failed an exposure check when a second clock adjustment made a frame too recent. The [CL1164](../cl1164_short_margin/README.md) ages were nominal. The full episode also applied inherited offsets. The table gives actual simulated side-camera ages in ms, including the held descent. The optical measurements in CL1164–69 already reflected the frames as rendered. Preserve their original results.

| Setup | CL1164 offers 1–2 / 3–6 / 7–9 | CL1170 offer 1 / 2–5 / 6–9 | CL1170 wrist target ±3 |
|---|---|---|---:|
| 0 | 32 / 47 / 20 | 36 / 55 / 36 | 49 |
| 1 | 53 / 38 / 65 | 51 / 34 / 51 | 37 |
| 2 | 44 / 59 / 32 | 44 / 60 / 44 | 57 |
| 3 | 38 / 23 / 50 | 57 / 39 / 57 | 43 |

Run `python -m scripts.continual.native_batch remount_play 0 1 2 3` then `python -m scripts.continual.remount_play_score`. Generation 577.64 Python CPU seconds for the completed histories. Replay time is in results.json. Simulation only.
