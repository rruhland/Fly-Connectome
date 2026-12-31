# CL2009 · Reading gravity across a camera change

**At 12 simulated remounts, a remembered gravity direction and a new idle image gave 0.200° mean blade tilt error.** Optical deviations patterned on the Desk extract increased error to 0.806°. Rotating the background five degrees fooled all 12 registrations. The public Desk data support a separate forecast of relative position. They do not establish physical tilt accuracy or a gain in powered returns.

[Protocol](PROTOCOL.md) · [Schedule](HELD.md) · [Input hashes](held.sha256) · [Observer](../../scripts/continual/roll_desk.py) · [Pilot](pilot.json.gz) · [Individual results](study.json.gz) · [Reproduce](reproduce.sh)

## What the Desk data support

The [public Desk 65 record](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/optical.csv) has relative positions in held ball radii. Independent image centers, an empty blade image and a measured vertical are absent. Use only each mark and its consuming read. At the third readable mark issue a horizontal curve for future host timestamps. Subtract a constant and linear speed per previous descent, pool the remaining relation between horizontal and vertical movement, and use that slope with nominal gravity for the next curve. The scoring target is the last position before a visible near-face low. Both that timestamp and the low can be identified only later.

All eight activations supported a forecast and an update. On 51, all curvature estimates start with zero slope and have 0.169 radii error, vs 0.078 keeping position fixed. On 52–58, the pooled mean absolute error was **0.234 radii** vs 0.526 for a straight line, 0.568 for constant position, 0.817 for the wrong sign and 0.423 using only 51. The latest single descent was better still at **0.199**. Prior observations helped on seven of seven against straight lines and six against constant position. The summed advantages were 1.545 and 1.596 radii respectively after omitting each comparison's most favorable activation. Against latest alone the pool lost on 53–55 and 57–58, tied on 52 and won on 56.

| Activation | Read lead ms | Pool | Latest | Straight | Constant |
|---|---:|---:|---:|---:|---:|
| 51 | 100 | .169 | .169 | .169 | .078 |
| 52 | 132 | .160 | .160 | .287 | .005 |
| 53 | 165 | .360 | .212 | .700 | .792 |
| 54 | 133 | .226 | .131 | .669 | .460 |
| 55 | 67 | .401 | .381 | .568 | .718 |
| 56 | 99 | .078 | .294 | .379 | .818 |
| 57 | 65 | .240 | .195 | .408 | .433 |
| 58 | 132 | .174 | .019 | .669 | .749 |

A .65–1.45 radius gate retained all eight scores but only five updates and changed the targets. Later error was .079 pooled vs .079 latest and .221 straight. In a secondary check the first window at or after activation gave .345 pooled vs .289 latest and .551 straight. Starting three marks later left four scores and reversed the comparison, .167 pooled vs .153 straight. A synthetic +5° rotation of the relative coordinates on 53–56 also reversed it, .278 vs .269. At −5° it was .431 vs .810. Selection of the record window and coordinate system matters. No hand release, physical contact, motor response or angle is inferred from these forecasts.

## How the simulated direction degrades

Each [CL1998](../cl1998_descent_reference/README.md) camera supplied eight chronological drops. Only earlier completed drops could estimate tilt on a revisit. Each profile has 84 revisits. Count zero tilt on missing information, giving 2.667° error without evidence. The new fallback uses the visible interior between two lows with a fixed image reference. It needs independent ball centers even when no valid stationary period is available. There were no updates on 36 stationary, carried and linear negatives under any stress. These controls do not establish a safe trigger.

| Desk profile | Original coverage | Error ° | With fallback | Error ° | Above 1.5° with fallback |
|---|---:|---:|---:|---:|---:|
| Original detections | 84 | .084 | 84 | .084 | 0 |
| Moving offsets | 76 | .737 | 83 | .537 | 6 |
| Offsets throughout | 53 | 1.374 | 83 | .603 | 6 |
| Added age variation | 84 | .173 | 84 | .173 | 0 |
| Moving offsets and age | 74 | .946 | 83 | .756 | 14 |
| Short history | 0 | 2.667 | 81 | .329 | 0 |
| Short with offsets | 0 | 2.667 | 81 | .817 | 12 |

Short means the gravity fit receives observations from 100 ms before the cue onward. With short history and offsets, the lateral and depth profiles reached 79 and 76 readings, with errors .856° and .922°. Both exceeded 1.5° on 14 revisits. Offsets replay departures from fitted quadratics in the eight observed Desk descents. They may include motion, timing and detector effects. These are sensitivity checks with partial information, no calibrated noise model.

## Before the first moving image

Learn from two completed synthetic drops, then detect the current idle blade and register the upper background using mutual ORB matches and a robust similarity transform. The new roll estimate adds this rotation to earlier gravity. Each cell gives coverage out of 12 and mean error in degrees including zero fallback. No knowledge of whether the wall changed was provided.

| Camera | Registration | CL1994 flow | Keep old roll | Moving offsets | Short with offsets |
|---|---:|---:|---:|---:|---:|
| Same | 12 / .106 | 11 / .297 | 12 / .105 | 12 / .781 | 12 / 1.418 |
| Rolled | 12 / .125 | 9 / .911 | 12 / 6.935 | 12 / .792 | 12 / 1.411 |
| Remounted | 12 / .200 | 9 / .934 | 12 / 6.895 | 12 / .806 | 12 / 1.466 |
| Different wall | 0 / 2.856 | 0 / 2.856 | 12 / 6.853 | 0 / 2.856 | 0 / 2.856 |
| Rotated wall | 12 / 4.911 | 7 / 4.136 | 12 / 6.889 | 12 / 4.765 | 12 / 5.320 |

On remount, the largest registered error was .40° originally, 1.82° with moving offsets and 3.60° with both short history and offsets. The latter two exceeded 1.5° three and four times. The unrecognized wall always fell back correctly. A rotating background can look like a camera change, so test a fresh trajectory before relying on long-lived memory. The advantage needs a responsive motor comparison and independent physical evidence.

## Reproduction

Run `bash artifacts/cl2009_roll_desk/reproduce.sh --check` at the project root with the public Git object locally available. All 16 tests passed, including regeneration of both archives excluding timing. CPU 3 with Python 3.12.14, OpenCV 4.12.0 and NumPy 2.5.4. Pilot and study timers total 9.52 CPU seconds (2.64 and 6.88), excluding exploration and tests. Registration and idle reading took 10.4 ms median and 15.3 ms p95 across 60 new images. These are CPU times excluding rendering. No hardware, private records, launcher, backpropagation, protected trials or changes to existing players.
