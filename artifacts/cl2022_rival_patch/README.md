# CL2022 · Preserving the learned contact offset on an opening or a withdrawal

**No direct saves and four prior wins lost across 211 matched shots.** Keep the ordinary movement. All 47 successful opening returns remained. The sole immediate loss in CL1993 game 23 missed the paddle by a lateral center offset of 103 mm. The change reduced that offset by only .25 mm. The public arrival estimate already put the ball 388 mm to the left. The next test should use the optical lead *before* this cue to start a wider movement.

| Panel and role | Contact | Legal | Stable | Stable gained / lost | Measured rapid turns/s | Jerk/speed in s⁻² |
|---|---:|---:|---:|---:|---:|---:|
| CL1987 stock | 104 | 99 | 94 | 0 / 0 | 1.282 | 753 |
| Travel | 103 | 97 | 90 | 0 / 4 | 1.040 | 748 |
| Patch | 105 | 99 | 96 | 2 / 0 | 1.334 | 752 |
| Both | 103 | 97 | 93 | 1 / 2 | 1.057 | 747 |
| CL1993 stock | 86 | 80 | 72 | 0 / 0 | 1.077 | 676 |
| Travel | 85 | 77 | 71 | 2 / 3 | .930 | 700 |
| Patch | 86 | 80 | 71 | 0 / 1 | 1.077 | 678 |
| Both | 85 | 78 | 70 | 2 / 4 | .951 | 701 |

The 117 eligible CL1987 approaches include stock 24/24, 14/16 and 10/11 on first, second and third offers. Both lost the third offer of game 18. The 94 eligible CL1993 approaches include 23/24, 12/12 and 6/8 on these offers in all four conditions. All four losses from the combined change came after withdrawing a preparation. The other 88 and 69 offers were outside this controller change.

On the 13 and eight complete misses, median ball-to-paddle-center distance fell from 177 to 134 and 147 to 113 mm with both changes. The arm also moved more slowly. Measured RMS speeds fell from 1.402 to 1.336 and 1.414 to 1.349 rad/s. Absolute jerk fell from 1056 to 998 and 956 to 945 rad/s³, while speed-normalized jerk worsened on transfer. Issued jerk per unit speed fell from 946 to 547 and 950 to 582 s⁻². No approach guard stops. All 2,532 grades and the summary cost 133.70 CPU seconds, plus an interrupted initial guard check with unrecorded cost. A command boundary was incorrectly rounded up after a contact. The corrected check converts to integer 480 Hz ticks first and retains the original angle tolerance. Combined movement generation alone took 1.93 and 1.92 ms at p99 for the 46 requests, excluding perception and simulation.

## What changed

The ordinary [CL908 player](../cl908_intercept_memory/README.md) uses the nearest 32 public arrival estimates to interpolate joint displacement, final rates and timing. Some retrieved movements have negative weights. Averaging postures can move the paddle away from the average demonstrated contact point.

The **patch** variant stores the corresponding optical offset between ball and paddle and the face normal at each learned endpoint. It uses the [TT1065](../tt1065_rotary_transfer/) body model to fit a regularized conversion from those six differences to five joint displacements once per demonstration. At a cue it compares the learned offset and normal with the optical estimate for the interpolated movement. It applies a single correction capped at .065 rad on each joint, retaining the acquired clock and rates. The **travel** variant integrates from the actual starting reference to the ordinary absolute endpoint. Stock withdraws toward the original motion during play. The **both** variant combines the changes and is the preregistered comparison.

All variants reuse the same public arrival estimate, carried optical gain and revision schedule. On short tracks, the fourth subsequent visible packet can change the movement beginning at that read. The full archive is never input to the motor. No new teacher generation, search, backpropagation or outcomes in the readout. This measures an acquired movement under a shared history. It cannot attribute an improvement to online learning.

## Replay and interpretation

Use every opening, wait and withdrawal with no pending renewal in the assisted [CL1987](../cl1987_rival_settle/README.md) development and [CL1993](../cl1993_rival_confirm/README.md) transfer archive. CL1993 was already published. The sole immediate loss was known in aggregate. Its detailed outcomes remained outside development for this comparison. Preserve the first observed cue after a replacement serve with no earlier playable offer. Include only direct awards at matched native snapshots. Later shots in the same game still begin with the *original* opponent, arm and memory history. Do not sum the changes into hypothetical streaks.

For stock, reissue all commands through the first boundary of contact, recovery, end or 46 reads. Compare the shared prefix with recorded measured positions and check contact and credit for every arrival. On every movement use the native approach and the same command sequence on two incoming height changes of ±1 mm. **Stable** means legal on all three. All variants have the same active movement window, ending before the earliest contact or end. The rates cover all five controlled joints at 60 Hz. Rapid reversals and speed-normalized jerk use the [CL1777 convention](../../scripts/continual/rally_reuse_score.py). A separate arm-only check through the approach uses the existing guard. It cannot certify full-body geometric clearance through recovery. The assisted tracker and extra public overhead camera remain. No real camera, hardware, launch or complete game evaluation.

## Reproduction

Retain the earlier archives and [protocol](PROTOCOL.md). In a separate checkout using the CL1725 environment, regenerate with this study's two JSON gzip archives and summary absent. Clock times and hashes of generated evidence can vary. The tests and checksums also work with the archived results.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 1 .venv/bin/python -m scripts.continual.rival_patch_trial earlier
taskset -c 1 .venv/bin/python -m scripts.continual.rival_patch_trial next
taskset -c 1 .venv/bin/python -m scripts.continual.rival_patch_score
taskset -c 1 .venv/bin/python -m pytest -q tests/test_rival_patch.py
```

[Results](summary.json) · [Player](../../scripts/continual/rival_patch.py) · [Native checks](../../scripts/continual/rival_patch_trial.py) · [Scoring](../../scripts/continual/rival_patch_score.py) · [Tests](../../tests/test_rival_patch.py) · [Checksums](files.sha256)
