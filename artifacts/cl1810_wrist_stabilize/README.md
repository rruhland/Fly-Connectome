# CL1810 · Register short turns using the angle of the orange streak

**The wrist check kept all 48 first recoveries across simulated turns, compared with 32 under a single line through the resting position.** Moving the object 20 mm sideways fooled a recent-center estimate 26 times in 96 attempts. The streak estimate rejected all 96. These are repeated exposures of **six** familiar drops. On 16 other simulated lenses, it kept only four of eleven recoveries without added motion, four at −6° and none at +6°. No transfer recommendation or control change.

[Plan](PROTOCOL.md) · [Measurement](../../scripts/continual/wrist_stabilize_pixels.py) · [Observer](../../scripts/continual/wrist_stabilize.py) · [Comparison](../../scripts/continual/wrist_stabilize_score.py) · [Primary results](results.json.gz) · [Tests](../../tests/test_wrist_stabilize.py) · [Hashes](files.sha256)

## What the camera can check

The [CL1808](../cl1808_wrist_motion_check/README.md) simulation paints a background fixed to the lens. Its texture gives no reference for movement. Instead, measure the local direction of relative movement within each orange streak. Use the long axis of its red-minus-blue weighted covariance. During a measured descent, multiply the average of the last two horizontal slopes by the vertical displacement between their centroids. Compare that predicted sideways movement with the measured change. A displaced object can retain its streak angle while appearing in the wrong place.

Use CL1808's same paired, distinct deliveries, first six wrist images for the resting reference, two downward steps of at least .4 resting radii, host age limit 68 ms and transverse tolerance .65 radii. When a slope is unavailable, use the earlier local line. Require current vertical spread of 1.1 resting radii and average downward image speed of 35 resting radii/s. This estimates relative motion only. No true camera transform, hidden timing, side proposals or launch and contact labels reach the check. It requires a measured new wrist component and never fills in a missing frame.

## Moving-camera replication

[Acquisition](../../scripts/continual/wrist_stabilize_images.py) reproduced all 24 historical drops and four inactive holds. Verified [CL1788](../cl1788_wrist_streak/README.md) records and decoded image hashes, CL1808 components and pulse timing. Keep the ordinary movement and the deliberate side interruption. The figures below are for the first authentic blank side recovery on each of the six [CL1794](../cl1794_side_play/README.md) drops with actual gains, at ±3° and ±6° added yaw, original wrist age and 16 ms older. Each alternative replaces only the current wrist exposure. The additional ±20 mm test is wrist-only. Error is mean absolute transverse disagreement in resting radii.

| Method | First / 48 | Error | Matches to ±20 mm / 96 | Matches to stationary object / 48 |
|---|---:|---:|---:|---:|
| Earlier line | 32 | .569 | 37 | 35 |
| Same with speed and streak | 32 | .569 | 37 | 0 |
| Earlier slope from previous mark | 38 | .482 | 41 | 0 |
| Slope of last two centers | 46 | .295 | 26 | 0 |
| Average streak slope | 48 | .064 | 0 | 0 |
| Require both 1/4 and 3/4 endpoint weights | 48 | .109 worst weight | 0 | 0 |
| Reverse the slope correction | 14 | .903 | 46 | 0 |

* Each of the six first recoveries also passed **without** added yaw at both ages. The first reads arrived 45–58 ms **after** the initial contact and before ordinary expiry. The next two blanks came at the ordinary stop. Across all five yaw settings and both ages, 13 of 20 later authentic marks passed, as did one 20 mm substitute on 178423 at +6° with the older exposure. Changing the endpoint weights did not remove this false match.
* Across all 80 blank exposures, no ±40 mm coherent displacement passed. If only the side image changed, 146 of 160 pre-area displaced [CL1792](../cl1792_side_mix/README.md) proposals still passed with a genuine wrist image. CL1793 moving area already rejected all 160. The wrist test cannot verify one-view clutter. At zero added turn it also matched 11 of 12 deliberately omitted readings at each age and 31 then 37 of 52 ordinary present ones. Omissions never reached the player.
* The original wrist line matched 65 of 120 unlaunched readings over the same ages and angles. The new check matched zero. Removing speed gave 64, and removing the streak let all 48 stationary substitutes pass at the first turned recoveries. The holds are four repeated unlaunched episodes. Both shutter timing and painted occlusion are simplified.

## Independent rendering and transfer failure

[CL1805](../cl1805_gripper_line/README.md) has nonlinear response, 17 shutter samples, different optics and independent clocks. [Rerender](../../scripts/continual/wrist_stabilize_transfer.py) all 96 descents and 24 holds with new yaw profiles at the wrist, checking every original decoded image hash. The side history stays fixed. The 11 eligible proposals are correct recoveries from [CL1804](../cl1804_new_desk/README.md). Counts below follow **0°, −6°, +6°** in that order. First-contact timing grades use the host read.

| Rule | Kept / 11 | Before contact | All genuine wrist matches / 192 | Stationary matches / 192 |
|---|---|---|---|---|
| Original line | 10, 10, 6 | 4, 4, 4 | 127, 85, 76 | 127, 85, 75 |
| Line with speed and streak | 4, 4, 0 | 0, 0, 0 | 46, 13, 10 | 0, 0, 0 |
| Average streak slope | 4, 4, 0 | 0, 0, 0 | 47, 30, 28 | 0, 0, 0 |
| Same without required streak | 5, 5, 3 | 0, 0, 0 | 103, 77, 71 | 104, 63, 62 |

No coherent substitute on a blank passed the primary rule. Side-only errors still passed 4, 4 and 1 times. On all wrist exposures it matched 4, 4 and 3 empty alternatives. The optical check has neither reliable early coverage nor general target identity.

## Can resting images and distance traveled rescue transfer?

These are separate follow-ups motivated by failures in the first partial replays. They do not change the primary results.

* [Resting spread](REST.md) · [Code](../../scripts/continual/wrist_stabilize_rest.py) · [Data](rest.json.gz). Require a streak two pixels longer than the maximum spread on the first six exposures. On the other renderer it kept 4, 4 and 3 of 11. A two-pixel requirement alone kept the same readings. The stationary errors across all 576 wrist trials fell from 109 using two pixels to 75 calibrating on one image and 60 on six. On the original simulator the six-image floor retained only 15 of 60 first recoveries across all ages and turns.
* [Distance from rest](FALL.md) · [Code](../../scripts/continual/wrist_stabilize_fall.py) · [New controls](../../scripts/continual/wrist_stabilize_lower.py) · [Data](fall.json.gz). Under constant acceleration from rest the square root of travel grows linearly in time. Replace the speed cutoff by requiring apparent acceleration of at least half gravity. Keeping the original streak cutoff retained all 60 first recoveries and removed the later 20 mm error. On the other renderer it kept 6, 6 and 2, including only one timely recovery at each angle. Omitting the speed requirement altogether matched those recovery counts but failed the historical holds.
* Combining learned spread and distance reached 9, 9 and 8, including four timely recoveries at each angle. It matched 82 stationary wrist substitutes and again lost 45 of 60 first recoveries on the original renderer. Removing the speed test gave the same transfer counts. **A descending track cannot establish release.** On all 24 unlaunched CL1805 offers we separately rendered continued hand lowering at .65 m/s and acceleration of 6 m/s². No fingers were drawn. Across 144 readings per movement the primary check matched neither, distance alone with the original streak matched one accelerating case, and distance with learned spread matched zero steady but 29 accelerating cases.

Retain the angle measurement for further passive tests. Require independent support and reversal evidence under short shutters and real moving backgrounds. No extrapolation can replace a missing image. There is no additional play, safety, release or hardware evidence here.

## Processing cost and repeatability

[Clock replay](../../scripts/continual/wrist_stabilize_clock.py) · [Clock results](clock.json.gz) · [Crop plan](CROP.md) · [Implementation](../../scripts/continual/wrist_stabilize_crop.py) · [Interleaved results](crop.json.gz)

Pinned to CPU 4 with **other cores under load throughout**. Rerender the six first changes at 0° and ±6°, both ages. Time image processing plus the public decision arithmetic, including controls, on decoded frames. Repeat 20 times per frame. The first pass had median 4.75 ms and 35 of 720 times longer than the interval from wrist stamp to host read. The camera-to-host interval ranged from 11.84 to 32.24 ms. This comparison assumes processing can begin at the stamp. The serialized stress adds 4.81 ms and the historical CL1794 extra side cost, starting both only at the later stamp. Excludes transport uncertainty, decoding, queues and motor work.

For a separate interleaved comparison, label connected regions only inside the bounding rectangle of all mask positives. If area ties, repeat full labeling. **Exact agreement** on 278 original and older history images and all 36 benchmark inputs. All 1,440 repeated decisions matched. The crop reduced median cost but missed more wrist intervals under this load.

| Paired measurements | Median wall ms | p95 | p99 | Max | Median thread ms | Over wrist interval / 720 | Over serialized interval / 720 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full | 4.81 | 22.09 | 27.57 | 80.85 | 4.79 | 28 | 203 |
| Crop | 3.83 | 20.18 | 29.74 | 90.31 | 3.79 | 31 | 90 |

## Reproduction

Use Python 3.12.14, NumPy 2.5.4 and OpenCV 4.12.0 in the [CL1725 environment](../cl1725_preparation_effect/README.md). Keep earlier artifacts. Existing acquisition files are reused. For a fresh render in a separate copy, remove this study's generated JSON archives only. Fresh timing records change hashes. The archived runs used **628.78 CPU seconds** including both camera families, additional held trajectories and both timing passes. Excludes tests and exploratory reading of intermediate records. Twelve tests passed.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
taskset -c 4 .venv/bin/python -m scripts.continual.wrist_stabilize_images 0 28
taskset -c 4 .venv/bin/python -m scripts.continual.wrist_stabilize_transfer 0 8
taskset -c 4 .venv/bin/python -m scripts.continual.wrist_stabilize_lower 0 8
taskset -c 4 .venv/bin/python -m scripts.continual.wrist_stabilize_score
taskset -c 4 .venv/bin/python -m scripts.continual.wrist_stabilize_rest
taskset -c 4 .venv/bin/python -m scripts.continual.wrist_stabilize_fall
taskset -c 4 .venv/bin/python -m scripts.continual.wrist_stabilize_clock
taskset -c 4 .venv/bin/python -m scripts.continual.wrist_stabilize_crop
taskset -c 4 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_wrist_stabilize.py
sha256sum -c artifacts/cl1810_wrist_stabilize/files.sha256
```
