# Can the wrist learn its orientation without a second camera and play?

**Yes for calibration. The table player still fails on half of eight new openings.** Calibration from the same moving wrist used in simulated bouncing works in live rallies. A new scan reduced the orientation error from 0.588° to 0.020°. Changing calibration alone saved none of the four immediate losses.

## What transferred

We used the corrected TT1057 assembly, 134° wrist lens and nominal surveyed camera chain from [TT1960](../tt1960_wrist_registration/README.md). The fixture is removed for games. The first three tests below take only wrist RGB at 30 Hz, encoders and the command reference at 60 Hz, and public score events. TT1440 retains earlier rays between sightings. TT1348 adjusts the waiting pose. TT937 sends five joint commands and holds the gripper. Table motor and rebound knowledge come from earlier experiments, including external-camera practice. This isolates wrist-only registration and live sensing. It does not establish that the full table player was trained with one camera.

The court and partner are native simulation with TT478. Serves add zero. An opponent loss keeps the count for the next serve. Only an actual failure by the arm completes a streak. These small panels cannot establish broad coverage or hardware performance.

* [TT2250](protocol.json) revisited all eight TT1485 starts, resetting the same motor checkpoint before each and stopping at two legal replies or arm fault. Replacing the stereo-trained TT1110 orientation with TT1960 changed all eight command streams. Both returned the first playable ball six times. TT1960 scored 2+, 2+, 2+, 0, 2+, 0, 1, 1 versus 11 total for the original. A plus marks censoring. One opening required another serve.
* [TT2251](../tt2251_wrist_streaks/protocol.json) preassigned eight unused measured openings and 16 continuation releases with TT1126. It carried memory in order without a cap. All ended in arm faults. TT2252 [reconstructed the decisions](../tt2251_wrist_streaks/summary.json) and compared a motor frozen at the initial checkpoint. Every action matched on the historical and fresh panels, 1,566 and 3,126 commands respectively. No measured online advantage.
* [TT2256](../tt2256_wrist_cross/protocol.json) replaced only the calibration. For each historical game it restored the exact TT2251 pregame memory. Earlier TT2256 results do not influence subsequent starts. All 4,019 commands were reissued and reconstructed. The [paired results](../tt2256_wrist_cross/summary.json) gain nine total entirely through one start. Two scores fell and five tied. The 20 on 4312 occurred in one uninterrupted point. Both medians were 1.5.

## What the camera could see

The surveyed radius, range from the encoder-derived aperture and slant of the sighting predict its apparent area. At focal length f, sphere radius r, distance d and angle θ off the lens axis, the approximation is π(fr/d)² sec³ θ. We accepted between 70% and 130% of that area. This filters incomplete color detections without needing the actual mounting rotation. We saw some marks at just 22–35% in the original calibration views. The area test alone cannot distinguish occlusion from color segmentation errors.

[TT2254](../tt2254_wrist_area/protocol.json) filtered the original images. [TT2255](../tt2255_wrist_scan/protocol.json) extended the sweep. Both failed the angular span guard and neither played. TT2256 reversed the direction of wrist roll during the pan. It recorded 18 images in 34 controls, holding out every third frame. Fourteen accepted training sightings constrained a single rotation by orthogonal alignment with known aperture and intrinsics. We required at least two distinct targets, six sightings and a second singular value at least 3% of the first.

On the **same eight accepted held sightings**, the [RMS projection errors](../tt2256_wrist_cross/fit.json) were 0.846 pixels with TT1960, 0.640 using all training marks on this scan and 0.135 with the filter. The simulated mount was used only to grade the angle. These are nearby views of the same fixture. The improved scan has not been tested on new drops.

## Would an external eye rescue the first reply?

[TT2258](../tt2258_first_reply/protocol.json) replaced the wrist estimator with TT1175 external plus wrist vision. It kept the improved TT2256 registration, assembly, motor, waiting pose and TT2251 pregame memory. We repeated the games to the first legal arm reply or arm fault and required identical results, including images, actions and events, within the hybrid condition. This changes both the extra image and the estimator. The last column is a single reply test.

| Start | TT2251 carried | TT2256 matched | TT2258 first reply |
|---|---:|---:|---|
| 9350 | 0 | 0 | floor |
| 3688 | 0 | 0 | missed contact |
| 4722 | 4 | 3 | legal |
| 7912 | 3 | 3 | legal |
| 7694 | 11 | 6 | legal, unmatched |
| 6739 | 0 | 0 | legal |
| 4312 | 5 | 20 | own half |
| 10687 | 0 | 0 | table side |

The cross-condition comparison failed its exact opening check on **7694**. Through the first legal partner delivery all discrete events and clocks match. The maximum component discrepancies were 2.11e−15 m in ball position, 1.05e−12 m/s in velocity and 6.91e−12 rad/s in spin. [TT2259](../tt2258_first_reply/summary.json) excludes this start from the paired analysis and preserves its result. Both made that first return. On seven exact matches, **three first returns each**. Hybrid saved 6739 and lost 4312. Five of seven had smaller median hybrid position errors on shared available estimates from six controls before the public partner award through four after. The 3.65 vs 46.95 mm on 6739 is worth distinguishing from the 8.98 vs 7.89 mm on 10687 where both failed. These errors are evaluation only.

There is little evidence for a camera-only solution to the opening failures. The same direct motor missed contact on 3688 with both estimators. In the next diagnostic hold the wrist posture and joint history fixed and separate motor feasibility from timing and optical precision before attempting a new fit.

## Verification and reproduction

Use the existing virtual environment in the repository root with PYTHONPATH=.:src, MUJOCO_GL=egl and one OpenBLAS and OpenMP thread. The following are python -m modules under scripts.experimental. Use a clean output location for generation. The TT1126 allocator depends on the historical manifest set recorded in [sources](../tt2251_wrist_streaks/sources.json.gz). To reproduce the enrolled assignments use the saved TT2251 protocol and its deck.

1. Run tt2250_wrist_table design, then run with slots 0 to 3. Run tt2251_wrist_streaks run in order for the new games.
2. Use tt2253_wrist_replay with slots 0 to 3. The original TT2251 verify routine compared initial assembly clearance against the final joint posture on its second game. TT2253 checks at initialization in each process and reissues all commands with identical RGB hashes, events, placements and native flight states. It also reproduces all three earlier successful checks. Run tt2252_wrist_scores for the full frozen and online reconstruction.
3. The two failed calibrations can be reproduced from the saved RGB and encoders by calling calibrate in tt2254_wrist_area and tt2255_wrist_scan. Both intentionally raise on inadequate angular span. Run tt2256_wrist_cross capture and then run with slots 0 to 3. Run tt2257_wrist_cross_audit.
4. Run tt2258_first_reply design and then run with slots 0 to 3. The original review raises on the unmatched opening. Use tt2259_opening_audit to report the exact subset and measured discrepancies.
5. Run pytest -q tests/test_tt2250_wrist_table.py for saved data checks, a public command reconstruction and both calibration guards.
