# Arm-return streaks with a moving camera

The SO-101 earned **253 legal returns** on the first new assignment with left plus wrist RGB. The first **187** were a single uninterrupted point. After the partner missed, the arm earned **66** more on the next point and then missed. The first wrist-only result on that assignment was two. [Independent replay](VERIFIED.md) checks the two points, commands, contact counts, score and geometry.

Eight fresh assignments from the TT905 allocator alternated compact and lateral requests. The allocator checked 2,390 earlier files and excluded the TT905 assignments and continuations. The 57° right-camera optics moved onto the gripper as in [TT1051](../tt1051_wrist_course/README.md). The left camera stayed fixed. Each player started at the same [TT937 checkpoint](../tt937_public_player/before_confirmation.json) and [calibration](../tt1051_wrist_course/calibration.json) learned over two earlier practice paths.

| Assignment | Exposure | Wrist only | Left plus wrist |
|---|---|---:|---:|
| 8205 | Compact | 2 | [253](online-00.json.gz) |
| 5167 | Lateral | 0 | [87](online-01.json.gz) |
| 14293 | Compact | 0 | [45](online-02.json.gz) |
| 12404 | Lateral | 5 | [8](online-03.json.gz) |
| 4830 | Compact | 0 | [51](online-04.json.gz) |
| 13355 | Lateral | 10 | [22](online-05.json.gz) |
| 6910 | Compact | 13 | [151](online-06.json.gz) |
| 13260 | Lateral | 2 | [44](online-07.json.gz) |
| **Median** | | **2** | **48** |
| **Total** | | **32** | **661** |

Left plus wrist earned more on all eight starts. The [151](online-06.json.gz) on assignment 6910 was one continuous point. The [87](online-01.json.gz) on 5167 began with an unplayable feed, then 78 and 9. Of 661 legal returns across the eight assignments, the partner answered 659. It missed on the other two. The scores are a small sequence with memory carried between games. The four compact starts contributed 500 returns and the four lateral starts contributed 161.

Wrist-only deployment earned **32** legal returns, median **2**, three zeros. Its [13](wrist-06.json.gz) and [10](wrist-05.json.gz) were continuous points. Native replay reproduced all eight scores, 4,128 controls, 79 racket contacts and 31 replies. Wrist-only deployment used just the 30 Hz wrist image and preserved calibration from earlier binocular practice. It estimates range from the known ball size and a history of moving rays.

Left plus wrist continues to fit the unknown rigid orientation using paired images and capture-time encoders. Both players update their own motor memory from public scores, carrying the changes between games. A new assignment resets the count. Serves, lets and absent deliveries earn nothing. A partner miss preserves the streak. A genuine arm fault ends it. The motor acts at 60 Hz from optical estimates, encoders and reference. The evaluator records ground-truth events separately.

[Independent replay of all 16 tapes](paired.json) verified 64,268 paired-view controls and 4,128 wrist-only controls. The histories matched across roles through the first playable delivery on each assignment. A [fresh RGB check](../../scripts/experimental/tt1054_prefix.py) also regenerated the opening commands through the first return or actual arm fault on each assignment. All 2,119 regenerated controls matched. The complete game checks reissue recorded commands. Only the first paired-view streak received full nonadjacent CAD checks.

The paired-view motor timing counts ended at 204 faults and 7,892 successes, up from 196 and 7,237 respectively. The routing memory grew from 253 to 273 examples. The orientation fit had accepted 22,145 pairs, including earlier practice. Its measured angle error ranged from 0.008° to 0.031° at the eight game boundaries. The wrist-only motor timing counts ended at 202 faults and 7,268 successes with 254 routing examples. The calibration stayed fixed at 82 pairs. Timing updates require an observed target and can differ from the score.

This simulation uses the original held paddle with **blade overlap of 3.42 mm with the fixed jaw and 2.08 mm with the moving jaw** at both [inspected resets](fixture.json). The nonadjacent court checks omit these interfaces. The longer-neck [TT1057 fixture](../tt1057_clear_fixture/README.md) eliminates this overlap in a separate short development test. Its 134° calibration and performance differ from this 57° experiment.

## Reproduce and check

The [protocol](protocol.json) also listed a fixed-stereo control. That longer control was deferred to conserve CPU. [TT1052](../tt1052_wrist_live/README.md) includes short paired fixed, stale, monocular and from-scratch controls. A direct comparison with fixed stereo over the eight full streaks remains open.

Run from the repository root. This protocol pins absolute paths in `/workspace/Fly-Connectome` and the measured-release cache at `/workspace/.cache/tt-data/deepmind-54cf18e-rallies.json`. The [runner](../../scripts/experimental/tt1054_wrist_streaks.py) validates completed games before resuming. Each saved game includes the command tape, point events, RGB and placement hashes, final motor and optical memories, and the digest of its starting memories. Rerun the [command witness](../../scripts/experimental/tt1054_witness.py) only on finished assignments. The [review](../../scripts/experimental/tt1054_review.py) checks both complete series and emits paired.json.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1
.venv/bin/python -m scripts.experimental.tt1054_wrist_streaks run --core 3 --roles wrist online
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_witness wrist 0 1 2 3 4 5 6 7
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_witness online 0 1 2 3 4 5 6 7
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_witness online 0 --cad
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_fixture
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_prefix 0 1 2 3 4 5 6 7
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_review
```
