# CL2102 · Can the same paddle recover sooner?

**Keep the existing grip until there is evidence of relative motion.** In simulation the wider support recovered 59 powered pairs vs 19 in 384 projected offers, with unchanged paddle material and direct controller. This depends on where the arm flexes. Near a centered restitution of .63, 17 of the 18 extra pairs depended on a favorable response at slower impacts. The full learner reached four pairs on 64 first offers. Sustained bouncing and physical transfer remain unverified.

## Two different sources of flex

A wider support footprint only helps if the attachment itself supplies appreciable angular compliance. Two idealized elastic support lines that span twice as much of the handle resist pitch four times as strongly. If 80% of the compliance came from there and 20% remained elsewhere in series, the total stiffness would increase 2.5-fold. At equal damping ratio that shifts the [earlier 3.12 Hz hypothesis](../cl2084_blade_clock/README.md) to 4.93 Hz. The quantity to check in an independently authorized recording would be **relative blade versus gripper angle** during ordinary movement and settling, alongside the forearm and a fixed background at the same exposures. A moving wrist-camera view or a quiet encoder alone cannot localize flex.

The actual support spacing, available overlap, contact area, tape stretch, mass distribution, friction, damping, clearance and response to unloading are unknown. The calculation keeps the existing flat blade and its center, the tape mass and the material law. It assumes that a wider span is physically possible. If the gripper, tape and paddle turn together, the support-spacing model predicts zero benefit from changing the tape. [Another SO-101 experiment](https://github.com/FelixW1020/so101-ball-balance/blob/958fc697e3af354c5699354dfa547c72b1baa4a7/NOTEBOOK.md#L330-L343) found just such motion in side video, with sway instead concentrated at the wrist and upstream. This is independent evidence on a different arm. Its code was neither run nor copied.

## What earned a return

Each row below includes waits and misses. Runs begin on physical contact two. Each consecutive return requires local upward face speed greater than 50 mm/s and **simultaneous rise and clearance of 45 mm** before expiry. Also check 50 mm. A passive initial bounce never counts. One powered pair therefore needs three physical contacts. The [CL2090](../cl2090_measured_posture/README.md) direct policy starts neutral. It reads paired optical detections, encoder observations, references and acknowledgements. No setup identity, blade motion truth, grading signal, extra stroke or new training enters the player. Every arm has its own experience. Frozen means all learning between drops is disabled, with the same acquired feedback operating during each attempt. Online includes the existing learned pitch preparation between separately supervised offers. That preparation and the reset to the original installation for each offer are simulated assumptions. The test does not establish unaided recovery, safe release detection or permission to move.

## Development using the historical desk models

[Protocol](PROTOCOL.md) · [Pilot data](pilot.json.gz)

The same eight historical drops interpreted eight ways, 64 offers per row. The virtual lens moves with the flexing blade here for exact comparison with [CL2093](../cl2093_blade_feedback/README.md). Both original and rigid baselines reproduced. The 80% assumption was fixed before this pilot.

| Assumed mount response | One / two / three | Two at 50 mm | Two replaying original commands | Median third-contact lift |
|---|---:|---:|---:|---:|
| Original | 36 / 0 / 0 | 0 | 0 | 14 mm/s |
| Wider, 40% of compliance at attachment | 36 / 5 / 0 | 4 | 5 | 66 mm/s |
| Wider, 80% | 42 / 10 / 1 | 8 | 12 | 132 mm/s |
| Wider, 100% | 46 / 11 / 0 | 9 | 9 | 132 mm/s |
| Rigid limit | 41 / 10 / 0 | 5 | 9 | 97 mm/s |

The 80% case recovered ten pairs with no displaced openings. Four nonlinear rooms produced all ten. Reissuing the original commands including preparation through their original expiry under the new mechanics earned twelve. This isolates a physical mechanism in the model and gives no evidence of learning on its own.

## Locked challenge

[Plan](TRANSFER.md) · [Installation manifest and dependency hashes](manifest.json) · [Projected results](proxy.json.gz) · [Rendered results](mjpg.json.gz)

Each of 32 installations has six fresh intended drops, each tested under two different material laws calibrated to the **same center restitution at 2 m/s**. Half the installations add position-dependent disk recoil under both laws. This gives 384 simulated outcomes per role from 192 distinct external drops. No result from either law enters the other history. The second half of the roster includes an alternative source of lateral error from spin. The full roster crosses grip modes with actuator fits, mounting tilt, side and wrist clock variations, jitter, camera dropout and variable acknowledgements on nominal 30 Hz reads. The camera rides on the gripper before the virtual hinge. This is a limiting case for geometry. An upstream component may also move the lens.

| Projected setup, all 384 | Activated | One / two / three / four | Pairs at 50 mm | Pairs on original commands |
|---|---:|---:|---:|---:|
| Original | 362 | 169 / 19 / 6 / 4 | 17 | 19 |
| Wider, 80% | 362 | 256 / 59 / 21 / 7 | 49 | 58 |
| Wider, 40% | 362 | 209 / 45 / 15 / 7 | 36 | 48 |
| Wider, 100% | 362 | 248 / 48 / 8 / 5 | 37 | 49 |
| Wider, 80% and unchanged decay rate | 362 | 264 / 68 / 27 / 7 | 55 | 61 |
| Rigid limit | 362 | 218 / 40 / 6 / 1 | 32 | 39 |
| Original frozen | 364 | 179 / 14 / 5 / 4 | 14 | 19 |
| Wider, 80% frozen | 364 | 253 / 30 / 6 / 2 | 27 | 58 |

**The mechanical effect passed the projected screen.** Wider supports under the 80% assumption gained 41 pairs and displaced one. The improvement was 10.4 percentage points, with a descriptive 95% room resampling interval of 6.0–15.4 points. Fifteen rooms improved on net, seventeen tied. Removing the best left +35 pairs. Median run length rose from zero to one. The maximum fell from five to four. Neither reached eight. Reissuing the original tape alone recovered almost the entire pair gain. A fully rigid blade had fewer pairs than the assumed partial reduction of flex. A faster mode can change phase at the next impact.

**Learning also mattered under the changed response.** Updating beat frozen by 29 pairs on the wider model, with 34 gained and five displaced. There were 22 gained and 19 lost openings. At original spacing updating gained five pairs net but lost ten openings. On the wider model first attempts tied frozen with four pairs out of 64 compared to two on the original mount. Across the next five offers the updating and frozen pair counts were 5 / 10 / 13 / 13 / 14 versus 3 / 3 / 7 / 6 / 7, respectively. Updating changed 314 reference histories. These contrasts combine learned preparation and motor memory. They do not isolate either component or establish table-skill retention.

**Motion still matters.** Of 269 common third contacts the wider model had higher upward speed on 229. Median lift was 94 vs −17 mm/s, with a median paired change of +87 mm/s. Yet 110 of its 256 openings were followed by a fast but insufficiently high third return, 19 by a slow third contact and 68 by none. Mean vertical face travel in the 500 ms hold fell from 17.3 to 5.4 mm while joint travel rose slightly from 5.32 to 5.39 counts. On 333 cases matched within 10% measured speed, measured jerk per speed rose from 565 to 570 s⁻² and rapid turns from 4.33 to 4.51/s. Command jerk per speed rose from 722 to 734 s⁻². No smoothness or safe-stop claim.

### Contact response and remount angle

[Diagnostic plan](ANGLE.md) · [Additional angle comparisons](angle.json.gz) · [Per-room restitution and pairs](restitution.csv)

The projected roster assumes centered apparent restitution from .568 to .677 at 2 m/s. These are parameter choices, not estimates of a particular paddle. At lower speeds the nonlinear material retains more energy. Disk recoil decreases apparent restitution off center. Each of the four rows below has 96 projected offers.

| Material and recoil | Original pairs | Wider pairs |
|---|---:|---:|
| Constant | 6 | 10 |
| Constant plus recoil | 0 | 1 |
| Speed-dependent | 11 | 35 |
| Speed-dependent plus recoil | 2 | 13 |

The difference remained positive under longer acknowledgements (28 vs 6 on 192), shorter acknowledgements (31 vs 13), lighter modal participation (30 vs 15) and heavier participation (29 vs 4). The contact law mattered even at similar first-impact restitution. In a **post hoc subgroup** of nine installations within .015 of .63, both supports had a median apparent restitution of .623 for constant material and .624 for speed-dependent material at the first recorded impact. Each median has 52 observed impacts in 54 offers. Powered pairs were 2 vs 1 with constant material and 19 vs 2 with speed dependence. Of 17 new pairs on speed-dependent material just one was also a new pair on its constant-material counterpart. This comparison includes the effect of different earlier lessons under each law. Below .615 there were only three vs zero pairs in 156 outcomes. Above .645 there were 35 vs 16 in 120.

In the preset wide-support angle stresses, a −1° change in pitch yielded 92 pairs and a +1° change yielded 40. Adding the same stresses to the original support after inspection gave 35 and 10. The original −1° arm gained 16 pairs without loss against the original unshifted setup. The simulation defines positive pitch as tilting the normal toward world +y and rotates the lens with the settled grip. Release drift and spin have directional biases. Do not translate a sign in this test into a physical adjustment.

### Rendered camera check

The first three drops of installations 0 through 7 under both laws gave **24 openings and three pairs vs ten openings and zero pairs** in 48 outcomes per setup. Every offer activated, two late per arm. Only one of 16 first attempts reached a pair. All three pairs survived 50 mm and came from speed-dependent material on two installations. Neither reached a triple. The earlier projected counterparts had 27 openings and two pairs vs 13 openings and zero pairs. This passes the positive-direction check on a small correlated subset. Its room-resampled pair difference interval includes zero. The renderer integrates motion over exposure, adds modeled fingers and detects marks from two decoded 640 × 480 simulated MJPG streams. These are known released balls, with no test of safe detachment or live timing.

## Shorter overhang with all flex upstream

[Second plan](OVERHANG.md) · [Separate manifest](overhang_manifest.json) · [Results](overhang.json.gz)

Because the tape itself could be rigid, we also tested moving the blade center 25 mm toward the wrist, leaving both cameras in place at Ready. This uses a disjoint 16 installations × four external drops × two laws, 128 offers per role. The modeled disk contributes 70% of pitch inertia. Its shorter moment arm shifts the modal frequency upward by about 8%, while also shortening the lever available for lift. The lens now follows the flexing grip. Joint dynamics, limits and controller remain fixed.

| Setup | One / two / three / four | Pairs at 50 mm | Pairs on original commands |
|---|---:|---:|---:|
| Original | 55 / 4 / 2 / 0 | 3 | 4 |
| Closer, release recentered | 61 / 5 / 1 / 1 | 3 | 4 |
| Closer, old frequency | 52 / 4 / 0 / 0 | 3 | 3 |
| Closer, release still at old world point | 52 / 2 / 0 / 0 | 2 | 3 |
| Original frozen | 64 / 1 / 0 / 0 | 1 | 4 |
| Closer frozen | 65 / 2 / 0 / 0 | 2 | 4 |

**Reject a shorter overhang as a repeat fix.** The sole additional pair disappeared with the best installation omitted. One triple was displaced. There were no extra pairs at 50 mm, when replaying the old commands or when preserving the old vibration frequency. Across 77 common third contacts the median signed lift change was +12 mm/s. Mean vertical face travel over the first 500 ms in hold fell from 19.2 to 15.2 mm, still substantial.

## Reproduction and audit

Reissued all 347,520 public reads in 5,792 simulated offer histories, checked by independent dense playback of the issued references. Nine tests passed. Timed pilots, validation, diagnostics and final scoring consumed 897.43 CPU seconds, excluding compiler children, inspections and tests. The initial score aggregation encountered empty strata for camera and spin settings outside the rendered subset. The report now omits empty strata. All generated histories and the locked comparisons were unchanged.

[Simulation](../../scripts/continual/support_span102.py) · [Validation](../../scripts/continual/support_span102_panel.py) · [Overhang](../../scripts/continual/support_span102_overhang.py) · [Angle](../../scripts/continual/support_span102_angle.py) · [Scoring](../../scripts/continual/support_span102_score.py) · [Tests](../../tests/test_support_span102.py) · [Summary](summary.json) · [Checksums](files.sha256)

Use the repository root and the [CL1725 environment](../cl1725_preparation_effect/README.md). Prior inputs come from ab8b06fc0f6952a697e341c0ba3f2e6281c94f4e. Check committed data with the last two commands. For full reproduction use a separate checkout with generated files absent from this study only. Retain PROTOCOL.md, TRANSFER.md, OVERHANG.md and ANGLE.md. Timing fields and their dependent hashes can change.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 3 .venv/bin/python -m scripts.continual.support_span102
taskset -c 3 .venv/bin/python -m scripts.continual.support_span102_panel lock proxy mjpg
taskset -c 3 .venv/bin/python -m scripts.continual.support_span102_overhang lock run
taskset -c 3 .venv/bin/python -m scripts.continual.support_span102_angle
taskset -c 3 .venv/bin/python -m scripts.continual.support_span102_score
taskset -c 3 .venv/bin/python -m pytest -q tests/test_support_span102.py
sha256sum -c artifacts/cl2102_support_span/files.sha256
```

The compressed records preserve every offer. Event fields are time, upward surface speed, radial offset, maximum simultaneous rise and clearance, outgoing ball velocity along world y and z, hinge deflection and apparent restitution, in SI units. Action digests cover all five issued offsets relative to the offer stance. Add the separately stored stance for total reference changes. The trace digest covers simulated pitch motion at controller reads and in hold. The inherited issued and measured motion columns give RMS angular speed in rad/s, RMS jerk, jerk per speed and rapid turns per second. The matched comparison rows in the summary give candidate and original commands followed by candidate and original measurements within 10% measured RMS speed. Coast is path length in joint counts. Face hold is absolute vertical travel in millimeters over 500 ms after expiry. Third-contact medians include all such events before expiry. Run arrays count thresholds 1, 2, 3, 4 and 8. Room intervals resample entire installations 20,000 times with both laws kept together. These descriptive sensitivity checks do not quantify uncertainty about the real hardware.
