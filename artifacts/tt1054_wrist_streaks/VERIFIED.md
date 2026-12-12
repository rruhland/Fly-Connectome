# First left-plus-wrist streak

**187 uninterrupted returns**, followed by **66** more after the partner's miss, earned **253** before the first arm fault. Both points used the 57° wrist camera and original fixed left view. This was the first assignment from the [eight-start deck](protocol.json). Wrist alone earned two on the same assignment. These counts describe one simulation.

| Measured launch | Legal arm returns | Partner replies | Controls | Racket contacts | Seconds | End |
|---|---:|---:|---:|---:|---:|---|
| 8205 | 187 | 186 | 17,888 | 374 | 298.125 | Partner missed |
| 3984 | 66 | 66 | 6,407 | 134 | 106.783 | Arm missed |
| Total | **253** | 252 | 24,295 | 508 | 404.908 | |

Each point starts with an unpaid serve and a partner delivery. There were 254 legal partner deliveries, including 252 replies to the arm's legal returns. A partner miss preserves the accumulated count under the [TT462 rules](../../scripts/experimental/tt462_streak_match.py). The first 187 returns belong to one continuous rally. The second point started from the next assigned serve.

## Independent reissue

The [source tape](online-00.json.gz) records all movement commands, public scores, physical event histories and placement digests. The [command witness](../../scripts/experimental/tt1054_witness.py) applied each action to a separate native court. It re-created the seeded partner, checked assigned placements and contact bodies, matched event and placement hashes, and recounted legal returns. A second pass checked geometry. Both passes reproduced the same award times and outcomes. They reissue recorded actions. They do not regenerate the RGB frames or the player decisions.

A separate [fresh RGB check](prefix-online-00.json) started from the earlier motor and camera checkpoint. It ran the player in a new process until the first legal return, accepting 42 new calibration pairs. The first **120 commands** and their physical event history matched exactly. The verifier opened the target tape only after generating the commands.

| Check | Point one | Point two |
|---|---:|---:|
| Solver and terminal positions | 143,101 | 51,257 |
| Minimum nonadjacent clearance | 13.884 mm | 14.971 mm |
| TT93 mount checks at control times | 17,888 | 6,407 |

Across 194,358 solver and terminal positions, no tested nonadjacent pair penetrated. The local camera mount check allows 4.02 mm at its existing support seat and 0.35 mm at other tested interfaces. **Adjacent blade and jaws are excluded.** A separate [fixture inspection](fixture.json) on each of the two actual starting poses measured 3.421 mm of overlap with the fixed gripper and 2.083 mm with the moving jaw. The camera board and supports weigh 34.355 g. The blade cleared the mount by 53.405 mm and the board by 61.202 mm at reset. The separate [longer-neck development fixture](../tt1057_clear_fixture/README.md) changes the blade position and camera. Its measured positive clearance does not apply to this streak.

[Native replay receipt](replay-online-00.json) · [CAD replay receipt](cad-online-00.json)

## Learning state

Both players began with the [same motor](../tt937_public_player/before_confirmation.json) and [82 previously accepted paired sightings](../tt1051_wrist_course/calibration.json). Left plus wrist accepted 8,498 more synchronized image pairs. At the end its calibration had processed 8,580 pairs and retained the latest 512. Each refit after initialization uses the retained pairs every four accepted observations. The known inputs include the old board orientation, intrinsics, mount location and arm dimensions. The 3-D change in optical orientation is inferred from images and encoders. Against the installed orientation, checked only after play, the error was 0.012° after practice and 0.021° after this streak.

The motor timing model recorded 251 successful targets and one unsuccessful target during this streak. Its cumulative counts changed from 196 unsuccessful and 7,237 successful to 197 and 7,488. Timing updates require an optical target, so the counts can differ from scoreboard totals. The 253 stored routing examples stayed unchanged. There was no frozen-memory comparison on this assignment, so this result cannot isolate the contribution of updates made during play.

## Repeat this check

From the repository root with the pinned data present, run the checks below. The first reissues the two points. The second repeats the command and event checks while sampling CAD. The [third](../../scripts/experimental/tt1054_fixture.py) measures the blade against both jaws and the camera assembly at reset.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=.:src MUJOCO_GL=egl LP_NUM_THREADS=1
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_witness online 0
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_witness online 0 --cad
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_fixture
taskset -c 4 .venv/bin/python -m scripts.experimental.tt1054_prefix 0
```

[All assignments and usage](README.md)
