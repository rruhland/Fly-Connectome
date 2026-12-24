# CL805 · A room can carry a learned vertical across camera moves

[Protocol](PROTOCOL.md) · [World and generator](../../scripts/continual/scene_vertical.py) · [Visual memory and scoring](../../scripts/continual/scene_vertical_score.py) · [Results](results.json) · [Tests](../../tests/test_scene_vertical.py)

**On 32 later encounters, angle error fell from 1.72° to .56°.** At each of eight first encounters the matcher abstained. It correctly recalled a reference on all four first returns to the earlier room, including two cases where that release supplied no new evidence. The [static ambiguity](../cl806_static_ambiguity/README.md) still applies to unfamiliar views. Here the learner has a gravity measurement from an earlier ball flight.

Each of four histories has ten releases and one held descent. The simulator projects a stationary irregular grayscale texture onto the external camera from a plane behind the arm. The camera changes roll, position and focal length, with the gripper view changing too. Grip is −2.5°, level or +2.5°. The history visits one scene, changes to an unrelated one and returns to the original scene at a new angle. The pose and grip orders are cyclic rotations across groups, so they are dependent. The texture is unusually distinct and the plane and lighting are stable. This differs from the original fixed-pixel background and is an assumed condition, not a reconstruction of the user's room.

From the first of five empty external frames, take ORB features on its upper half. Find mutual descriptor matches with each earlier record. Use RANSAC to estimate a 2D similarity. Require distributed inliers in both images, at least 12 inliers, at least 30% support, and scale in [.75, 1.3]. Select the strongest supported record by inlier count. Apply its image rotation to the level axis learned from [CL801](../cl801_gravity_memory/README.md) rebound curvature. Subtract the resulting reference from the current stationary blade angle. The estimator sees no scene number, true angle or camera pose. The approach draws on the [pinned scene tracker](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/scripts/continual/bounce_scene.py) and [OpenCV ORB](https://docs.opencv.org/4.x/db/d95/classcv_1_1ORB.html). The saved state uses two moments and one set of point and descriptor bytes per informative release. It is serialized after each offer. No pruning, real-time budget or physical persistence claim.

| Prior on 32 familiar offers | Available | Mean absolute error ° | Within 1° |
|---|---:|---:|---:|
| No adjustment | 0 | 1.72 | 10 |
| Pool without registration | 31 | 5.98 | 3 |
| Last flight without registration | 31 | 4.47 | 13 |
| Strongest, opposite rotation | 30 | 6.65 | 17 |
| Strongest, ignore rotation | 30 | 3.47 | 17 |
| Last informative, registered | 22 | .93 | 21 |
| First informative, registered | 23 | .87 | 21 |
| Strongest, registered | 30 | .56 | 27 |

Unsupported estimates count as zero adjustment. On 20 changes of view the strongest estimate averaged .60° vs 1.21° for last informative. On 12 unchanged views the comparison reversed, .50° vs .46°. On the four first returns to A it averaged .46° vs 1.88°. Mean errors by history .71°, .32°, .93° and .28°. No matches to an untextured image. Of the 40 releases, 33 supplied curvature. No held descent caused activation or learning. These estimates came from the unchanged reset traces. [CL807](../cl807_scene_ready/README.md) applies them in closed loop.

Run at repository root with the [CL775 environment](../cl775_launch_energy/README.md). Generation and verification used 147.50 Python CPU seconds excluding Node.

```sh
python -m scripts.continual.scene_vertical
python -m scripts.continual.scene_vertical_score
python -m pytest -q tests/test_scene_vertical.py
```
