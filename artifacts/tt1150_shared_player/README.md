# One RGB interface across two tasks

[CameraPlayer](../../scripts/experimental/so101_shared_camera.py) receives RGB frames, joint angles, servo targets and public table scores. A caller supplies a named goal at each point boundary. One frozen camera orientation learned on eight table tennis prefixes and a common 134° lens survive the switch. The common camera uses surveyed link geometry, known intrinsics, known aperture and the approximate initial orientation in TT1059. Both views use the corrected attachment. Each task keeps separate motor memory. The table player starts with the TT937 pre-confirmation checkpoint.

| Deployment | First table start | Geared bounces | Table after reload | Table if skipping bounce |
|---|---:|---:|---:|---:|
| [Wrist only](wrist.json.gz) | 1 | 21+ | 0 | 0 |
| [Wrist and exterior](hybrid.json.gz) | 2+ | 22+ | 2+ | 2+ |

Both table starts are historical. A plus means two legal table returns or seven seconds of bouncing at cutoff. All 420 commands per drop, the full RGB stream and the physical trace reproduced the corresponding [TT1145 first drop](../tt1145_unseen_dynamics/README.md). After 21 and 22 response updates, saving and loading the player preserved table memory. Returning to the table matched the control branch on every image, command, award, event and end memory. The wrist-only comparison matched 137 commands, including the missed opening. With both cameras all 224 matched. The stored bounce estimates remained intact. This tests memory isolation under a task switch. It does not establish high table scores on the shared lens.

## Calling the player

From the repository root with the root and src on PYTHONPATH, pass the TT1059 approximate moving lens and optional surveyed left lens to the constructor. Supply the public bounce command limits, level starting center and target rise. Use the table settings for the SO-101 direct motor. Call begin once per point. The 60 Hz loop supplies one image per enabled camera on each even table tick and None on odd ticks. During bouncing supply images every tick. The gripper command remains zero. Call on_return with the side of each legal table return, and on_arm_failure on a missed incoming shot. Save between points. Load only a checkpoint from the same assembly.

```python
from scripts.experimental.so101_shared_camera import CameraPlayer

player = CameraPlayer(nominal, bounce_limits, center, rise, left=left_or_none)
player.begin("bounce")
for frames, angles, reference in packets:
    command = player.step(frames, angles, reference)
    send_to_simulator(command)
player.save("return-memory.json")
```

The [reproducible integration test](../../scripts/experimental/tt1150_shared_player.py) includes the complete table and bounce loops. [Protocol](protocol.json) · [Wrist checkpoint](wrist-memory.json.gz) · [Paired checkpoint](hybrid-memory.json.gz)
