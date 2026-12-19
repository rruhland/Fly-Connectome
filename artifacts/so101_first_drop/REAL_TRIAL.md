# SO-101 first physical drop

**Simulation preparation only.** This repository has no tested hardware bridge for this policy. No autonomous motion, USB reads, motor connection or power changes are part of the benchmark. Obtain the operator's explicit go-ahead before hardware work. Stop before any powered drop if attachment, controller limits, separation, timing or independent stopping are unverified.

## Check both views before any release

[CL585](../cl585_view_check/README.md) found that the wrist could miss the ball for the entire early window even when the external camera saw every frame. The next four observations were too late for the original decision. Inspect visibility near release as well as over the paddle. The provisional arrangement uses a gripper-mounted camera moving with the wrist and one fixed external camera, each at 30 Hz. Verify actual timing separately.

After explicit authorization for hardware work, use an unpowered, secured assembly and a supported stationary ball with hands clear. Record separate views across intended release heights and offsets, including the edges of the region, plus the same backgrounds with no ball. Do not release the ball for this check. Use a separate private directory per configuration. Keep calibration and images local.

For **existing local files**, place paired frames under `held/` and `empty/` as individual NumPy `.npy` arrays of shape `(2,480,640,3)`, uint8 RGB, external first and wrist second. Run without a hardware bridge or calibration.

```sh
python -m scripts.continual.view_check /private/check
```

Inspect suspect indices in sorted filename order starting at zero. Missing candidates on held frames or any candidate on empty frames fail this screen. Check framing, obstruction, exposure and background and repeat the same positions. Visually confirm that detections correspond to the intended ball. A clean result only establishes candidate presence and absence in the supplied samples. The [release diagnostic](../cl584_partial_rays/README.md) missed two of six simulated falls and accepted coherent replays. Neither tool clears an actual drop. Keep the separate recording and independent stopping checks below.

For a view-by-view report on those same files, run the following diagnostic.

```sh
python -m scripts.continual.view_margin /private/check
```

For each camera, `suspect` lists missing candidates on held frames or unexpected ones on empty frames. Indices start at zero in sorted filename order in each folder. `closest` gives the smallest estimated clearance in pixels between a candidate silhouette and an image edge. It covers detected candidates only. Inspect that frame and every suspect frame locally. A missed ball has no measured clearance. Retain empty-scene failures even when the wrist framing improves. In [CL635](../cl635_static_selection/README.md), changing the simulated wrist angle restored early stereo on a higher drop. It cost one flight and did nothing to remove a false detection in a separate external view. Choose framing from actual recordings and check the lowest, highest and sideways positions. No simulation angle is a mounting recommendation.

## Check whether two views actually contribute

[CL601](../cl601_view_swap/README.md) changed the simulated camera pair while preserving the release and arm. With the weaker pair the first motion was based entirely on the external camera. Both cameras were enabled. For disconnected checks, inspect which observations contributed to the first proposed command. A camera producing images does not establish that triangulation succeeded. Record the fall from the intended starting height and examine paired detections from release through first contact before interpreting a rehearsal. Do this with motors disconnected. Treat an initial run of single-view estimates as a failed two-view check.

Use the [CL607 early stereo diagnostic](../cl607_first_stereo/README.md) on the same private, immutable recording format as CL600. This runs the duplicate check first and writes no commands. Supply a measured bus allowance in nanoseconds and a surveyed blade angle in degrees.

```sh
python -m scripts.continual.first_stereo /private/recording --role online --bus-ns "$BUS_NS" --roll-deg "$ROLL_DEG"
```

Read `early.modes` and `timing` together. A packet counts as paired when the current position used both views. The screen looks for three such packets through the first timely movement proposal. A missing wrist detection or an unpaired geometry result warrants inspecting the relevant images and timestamps. Later visibility cannot change an earlier proposal. A clear report covers only this recording and does not establish safe operation.

[CL603](../cl603_range_cross/README.md) improved simulated scores using a near-rest assumption when initial stereo was missing. This assumption is unverified on hardware. [CL606](../cl606_late_range/README.md) produced good flight counts with no detectable arm movement before first impact in half the projected trials. Keep the original stereo check. Do not use the simulated fallback to clear a physical release.

[CL600](../cl600_side_rehearsal/README.md) adds the stronger steering comparison to the private file workflow below. It still had timing failures even without image processing or physical transport. Keep this check disconnected.

```sh
python -m scripts.continual.side_rehearsal /private/recording --role online --bus-ns "$BUS_NS" --roll-deg "$ROLL_DEG"
python -m scripts.continual.side_rehearsal /private/recording --role frozen --bus-ns "$BUS_NS" --roll-deg "$ROLL_DEG"
```

## Rehearse the transferred vertical response on files

[CL591](../cl591_first_response/README.md) removes the fixed bounce effort, the explicit outgoing target and the passive first-contact mask. This controller still requires a known starting pose and a static mount survey. The [offline timing check](../cl592_axis_rehearsal/README.md) uses the same recording format and duplicate preflight described below. In a separate process on a private, immutable recording, supply the measured bus budget and independently surveyed roll. The script returns aggregate timing and proposal counts only.

```sh
python -m scripts.continual.axis_rehearsal /private/recording --role online --bus-ns "$BUS_NS" --roll-deg "$ROLL_DEG"
python -m scripts.continual.axis_rehearsal /private/recording --role frozen --bus-ns "$BUS_NS" --roll-deg "$ROLL_DEG"
```

Timing and visibility of the first four usable observations matter. Simulated first command at 167 ms left one or two encoder samples before impact. In eight matched recordings, omitting the first usable observation suppressed the intended first command. Omitting the fourth stopped replay **after** the first command. Real stopping and clearance must work even if both cameras disconnect immediately following a write. Reject lost frames, stale exposures and missed deadlines in disconnected rehearsal. Preserve failed runs. Do not extend tracking timeouts to obtain more proposals. No physical connection or drop is authorized by a passing report.

## Reject repeated images before disconnected rehearsal

[CL581](../cl581_static_scene/README.md) found that the surveyed controller accepted a frozen pair of camera images with advancing timestamps and proposed movement at 167 ms in both scenes. The first second contained 23 and 18 nonzero proposals. Timestamp checks alone cannot establish a release. Any apparent motion request before a real release is grounds to stop. A stationary object with fresh sensor noise can still pass a duplicate check.

For an **immutable local recording only**, use the [CL562 format and inputs](../cl562_mount_guard/README.md) with the additional duplicate check. Supply an independently measured bus budget and surveyed roll. Repeat with frozen if comparing adaptation.

```sh
python -m scripts.continual.checked_rehearsal /private/recording --role online --bus-ns "$BUS_NS" --roll-deg "$ROLL_DEG"
```

A repeated image in either stream rejects the file before motor replay. Review exposure counters and raw footage on the private machine. An unchanged scene can legitimately repeat. A clean result establishes neither exposure freshness nor the presence of a moving ball. Require independent release evidence and tests on empty scenes, a held ball and distractors under the actual lighting. This offline check cannot stop an arm. Historical programs below lack this preflight.

## What would count

Save an immutable table-only checkpoint before any bounce experience. The first physical release after launch is the first-drop record, including a miss, dropout, override or abort. Allow changes to memory as that very first ball moves. Separate geometric calibration from practice. Record all prior bounce-specific tuning, supplied goals and controller logic. A bounce-assisted policy can evaluate a transferred motor, but cannot demonstrate independent acquisition of a new skill. Keep any later improved attempts separate.

Record overhead time, attempted release, contacts, qualified flights from the first contact without a gap, peak height and lateral drift, number before the first request or manual intervention, elapsed time to loss and censoring. Use a six-second comparison window for the benchmark and retain the full run through loss or safe stop. Three and ten consecutive flights are intermediate milestones. Passive bounces count as physical flights. A claim of useful active control additionally needs evidence of timely joint motion and better repeat results than the stationary comparison.

## Prepare without teaching the drop

1. With the assembly safely supported, inspect the attachment. Record the actual blade center and plane relative to the jaws, ball diameter and color, racket and attachment mass, center of mass and lever arm. Check jaw, camera, cable and table clearance. Use a rigid anti-slip retention method rated for the load. Do not count tape alone as a verified attachment. A load that cannot be held safely ends the test.
2. Start with one rigid camera on the gripper housing near the fingers, looking past the jaw, and a fixed camera off to one side of the arm. As an initial guess place the fixed lens roughly 24 cm to one side, 38 cm back toward the arm base and 74 cm above the paddle center, outside the swept volume. Aim near a point 0.13 m above the blade. This is the elevated simulation configuration, with about 47° vertical field of view. Secure the camera independently of the arm. Prefer a matte contrasting backdrop without bright lines. Adjust to avoid the falling ball overlapping a cable or the arm. Confirm the whole intended volume is visible from at least one view. A bench survey supersedes these simulated guesses.
3. Verify frame size, timestamps, focus and exposure in each live feed. Use the correct lens profile for that resolution. Register the fixed camera to the base and the wrist camera to the housing. Validate with held-out surveyed marks and a stationary 40 mm target at several heights and offsets. Measure both monocular and paired error. Check the camera-to-encoder time offset during a separately authorized safe motion. Use capture-time encoder history and reject stale pairs. A shared capture request does not synchronize two USB exposures.
4. Use the existing calibrated follower limits, watchdog, thermal checks, independent stop and a single bus owner. Keep the base clamped, cables clear, workspace guarded, hands and face outside the sweep and a physical cutoff accessible. Test stopping and handling of missing observations with the load supported. Determine a safe response to a fault before enabling motion. Do not use raw simulator speeds, torque assumptions or joint references as physical limits.
5. Replay timestamped data with motor output disabled. Measure actual frame age, inter-camera skew, trajectory errors, joint feedback gaps, command latency and jitter. Match the simulation to those measurements and rerun the challenge. Confirm the control path meets the adopted deadlines and rejects stale inputs. The current simulated 60 Hz controller with 30 Hz images assumes synchronized cameras, ideal current encoders and a fixed delivery lag. Its simulated drops alone cannot clear this check.

## First release and controls

Only after readiness and authorization, use a repeatable hands-clear gravity release over the center of the stationary horizontal blade. The candidate nominal release has the ball center about 23 cm above the paddle center. Keep the release fixture outside the full allowed sweep. Record raw video from both views, encoder and issued-command timestamps, observer confidence, intervention status and checkpoint identity. Abort for attachment movement, any limit, unexpected motion, tracking loss beyond the validated budget, person entering the sweep or a fault. Never reach into active motion to catch a ball.

A second observer should score the original video independently of the controller. The simulator requires a face impact, a clean separation, at least 45 mm of rise, 65 ms of ascent and 10 mm gap. Qualify contact only where the available video supports the call. At 30 fps, 65 ms is only about two frames. Mark ambiguous contacts and report a lower bound rather than rounding up. Where feasible, add a separate fast side-view recording for adjudication, never as an extra control input. After preserving the first result, use the same release rig for safe stationary, frozen, cold and continued-learning comparisons. Do not pool these repeats with the first release.

## Offline evidence to review before enabling any device

- [CL448](../cl448_table_snapshot/README.md) supplies a table-only checkpoint and a command replay. This starts after ball detection. [CL449](../cl449_async_views/README.md) separately models regular 30 Hz cameras with 16.7 ms skew, fixed 50 ms delivery and 30 Hz simulated bus exchanges. Record both capture and arrival times per stream in a physical dry run. Verify that paired position estimates improve on the fixed camera alone with measured skew, dropout and calibration uncertainty.
- [CL454](../cl454_one_contact/README.md) detected some mount changes from one deflection but failed to rescue either +4° drop. Prefer a stationary survey before releasing anything. The simulated circular red blade fit assumes the handle center, shape and thickness. Treat an unrecognized blade, obstructed edge, uncertain calibration or mount slip as a reason to stop. Keep the first drop free of prior drop data.
- [CL458](../cl458_issued_action/README.md) showed that a roughly 21°/s reference could still produce nearly 30°/s measured over 50 ms. Audit actual tracking with power disabled for data replay and use independent physical supervision and limits for any separately authorized motion. Limits from simulation are unsuitable for configuring hardware. The first-drop protocol still requires a six-second comparison. The three-second pilots do not qualify.

## Rehearsal with staggered cameras

For a recorded, registered pair stream with one wrist view and one outside view, use [CL466](../cl466_staggered_preflight/README.md) to check exposure alignment, available observations and deadline misses before considering any motor output. Verify against surveyed stationary and moving targets at release height and close to the blade. Check the first 200 ms separately. The paired synthetic estimate sometimes had a larger early error than the fixed camera. Confirm that discarded results cause no stale movement. No device bridge or physical safety interlock has been validated.

On the six-second [CL460 simulation](../cl460_six_seconds/README.md), the standard candidate reached eight qualified flights at center and tied the stationary three with several changes together. [CL465](../cl465_split_feedback/README.md) found ten at center or six in the changed setting with different experimental configurations. No single controller earned both results. The simulated exposure times and assumed level blade must be checked physically.

For repeat trials, recheck the fixed and gripper registrations against independent surveyed marks after handling the arm or racket. [CL471](../cl471_wrist_drift/README.md) and [CL472](../cl472_ray_plane/README.md) reduced some simulated registration errors but also degraded a correctly registered setup. Keep automatic ball-based recalibration disabled. A persistent disagreement between views calls for inspection of timing, optics and mount security before motion.

The [CL476](../cl476_tool_coordinates/README.md) and [CL477](../cl477_failed_transfer/README.md) table lessons apply only when the same tool and attachment persist. A correction from the simulated table arm cannot establish the roll of a newly attached real racket. Keep physical calibration separate from table training. A transferred offset can cause motion at the first write, before a ball is visible. During disconnected checks compare the initial requested and measured posture, direction, caps and timing against independent physical measurements. A missing ball is insufficient as a stop mechanism for this controller. No powered test or automatic alignment is authorized by these examples.

## Optional stationary cross-check

The [printable survey](../cl484_metric_face/README.md) checks the plane of a supported, unpowered racket from two registered views after permission for a physical check. Remove the paper before movement. Keep measurements local. A 2° optical-axis shift passed the check in 47 of 180 synthetic cases. A common camera-frame tilt is invisible to the test. Independently check the reference to gravity and each camera pose. Stop on any discrepancy or missing evidence. [CL479](../cl479_tool_identity/README.md) showed that a stale table attachment estimate can cut the simulated first drop to one flight. Do not carry over the simulated offset to an unmeasured real mount.

The [CL555 simulated result](../cl555_roll_memory/README.md) depends on observing the blade orientation. Do not use the circular silhouette fit on an unknown paddle. An oval test shape produced roughly 2° of apparent roll error in [CL556](../cl556_plane_check/README.md). The [CL557 single-view diagnostic](../cl557_grid_pose/README.md) uses a separate [dense pattern](../cl557_grid_pose/paddle-plane.pdf) and four corner clicks with a fixed camera. CL484 remains the two-view check. Both require independent verification of the gravity reference. A .5° registration error escaped every CL557 image-fit check. Neither result can be passed straight to an actuator. Use only after authorization with the assembly stationary, supported and unpowered. Remove all calibration materials before any motion.

## Disconnected command rehearsal

Use the [recording schema](../cl489_shadow/README.md) and [encoder-based stop check](../cl491_encoder_start/README.md) only on registered, locally saved images with an independently checked mapping between real and model angles. Keep exposure, availability, encoder and command clocks comparable. Measure acquisition through the point at which pixels can actually be processed, including buffering. Compare simulated missed packets with [per-image scheduling](../cl492_image_queue/README.md). The control frequency and encoder units in these checks are assumptions. No real arm configuration or calibration is supplied.

A motor alone continued issuing a change 100 ms into an outage. The disconnected replay ended within 67 ms on 50 synthetic outage cuts after quantizing the initial angle. This means the program stopped computing commands. The last position could remain active on real hardware. Verify a separate safe hardware response before any powered release. On the slow-camera simulation, [dropping the wrist view](../cl493_deadline_view/README.md) reduced one trial to a single flight. [Deferring an internal update](../cl494_deferred_read/README.md) preserved all six ideal tapes in simulation. Do not extend an expiry threshold to get the same effect. Verify total exposure-to-actuation delay, hardware limits, repeatable stopping, and independent physical registration before considering the adapter.

[CL495](../cl495_guarded_read/README.md) now combines per-image timing, delayed stereo, encoder quantization and expiry in one file-only check. Use it on local recordings with both camera readiness times. All 50 simulated cuts ended computation within 67 ms. The residual timing budget excludes command processing and bus delay. Require independent measurement of physical stopping. Keep raw optical readings as the reference after [CL499](../cl499_optical_retest/README.md). No physical clearance follows from these tests.

## Release clearance and timing

The [stationary clearance map](../cl506_release_clearance/README.md) found handle impacts inside the simulated blade outline. A reference point 24 mm toward the handle was enough with outward drift. All sampled points within 16 mm reached the blade on this virtual fixture. Neither distance defines a safe physical region. With the real tool supported and unpowered after permission, survey the raised handle, jaw, mount, cable, camera and fastening materials against the full ball diameter and expected sideways drift. Independently verify level, release height and actual first-contact area. Keep any calibration separate from ball practice. Do not replace a scored miss with a preferred release.

On [straight](../cl505_scatter/README.md) and [diagonal](../cl508_diagonal/README.md) releases the first ball-driven change at 167 ms left only about 44–56 ms before first blade contact. Measure the time from exposure to actual measured joint motion, including camera transport, computation, bus, and actuator lag. A computed request before impact alone is insufficient. Keep the area free of hands during motion and do not proceed on an unverified timing or stopping budget.

## Exposure time and command deadlines

For the current simulation candidate, use the [timestamped disconnected check](../cl519_guarded_exposure/README.md) on private recordings with the [CL495 schema](../cl495_guarded_read/README.md). Record each camera's true exposure, arrival and processing completion, encoder acquisition and availability, and the actual intended write time on a common clock. A packet arriving two frames after exposure still describes the scene at exposure. Never infer real exposure time by subtracting a constant three internal ticks. The CL516 constant shift applies only to the synthetic schedule.

A packet first marked ready exactly at the write can trigger expiry even when frames arrive regularly. The [60 ms rehearsal](../cl520_expiry_margin/README.md) reproduced ten complete tapes out of twelve. Two stopped early. Both frozen and updating compute exceeded the remaining 6.67 ms on some [isolated writes](../cl522_write_latency/README.md) before adding any device latency. Do not relax expiry to preserve a rally. The adapter does not enforce end-to-end completion deadlines or stop powered hardware. Require an independently validated physical stop, deadline behavior and attachment before powered use. [Matched controls](../cl521_clock_controls/README.md) again struck the handle on every handle-facing release. There is no verified safe physical drop region.

## Read before writing

[CL524](../cl524_wrist_exchange/README.md) sampled the arm with the wrist exposure, 16.67 ms before the command. This retained 52 of 64 simulated flights over four releases. It also changed how the same physical actuator lag appears in the encoder record. Do not use the [relative response flag](../cl525_relative_drive/README.md) to enable adaptation or infer physical delay.

Use the disconnected [CL526 check](../cl526_write_guard/README.md) on private recordings to include encoder availability, camera completion, motor computation and an explicit conservative transmission allowance. The provisional 2 ms bus budget and 3 ms compute budget left only 1.67 ms slack in simulation. Measured computation under load missed a deadline on all four replays. This rules out relying on the provisional schedule. Require measured worst-case timing, independent physical stop verification and explicit authorization before any powered test. Stopping the replay only prevents further proposals.

## Disconnected rehearsal with continuous updates

Use [CL551](../cl551_consumed_guard/README.md) for a file-only rehearsal with the [same learned updates](../cl533_compact_updates/README.md) on a dedicated process. Provide the [CL495 recording](../cl495_guarded_read/README.md) and an independently measured, conservative bus budget in nanoseconds. Keep registration and recordings local. The compact calculation reproduced every tested proposal. Its median cost was .225 ms, but under load seven of 3,350 calls missed the assumed write deadline. A [lighter test](../cl535_compute_reserve/README.md) still recorded a 65 ms stall, and one of two synthetic RGB sequences expired. Reserve compute for the control path and verify tracking-loss rejection. Expiry and late results must suppress further writes. An independent stop is still required even if every recording passes.

Run `python -m scripts.continual.consumed_guard /private/recording --bus-ns N` with N set to the measured conservative allowance. Older rehearsals including [CL534](../cl534_compact_guard/README.md) could let a queued packet refresh the watchdog before the motor received it. CL551 checks the exposure actually presented to the motor on or before the current write. Reject a stale or unused track. Two of the four CL551 recordings still missed deadlines on measured host time.

Use CL524 as the early-read simulation comparator. Do not shorten the movement time using the inferred response delay. [CL530](../cl530_learned_lead/README.md) reduced flight counts in both camera setups. No real device, fixture clearance or timing has been validated.

## Did the arm actually move in time?

A write before first contact leaves another question. Was there any detectable motion before the earliest plausible contact? For paired, synchronized encoder recordings, the [file-only timing check](../../scripts/continual/motion_margin.py) computes the first measurable separation from stationary. Run `python -m scripts.continual.motion_margin /private/paired.json`. No command or device access is involved. Keep recordings and timing calibration local.

Use a JSON object with four fields. Supply integer nanoseconds on the same release-relative timeline for both runs.

| Field | Measurement |
|---|---|
| write | Time the first ball-driven write was actually issued |
| earliest | Earliest plausible contact time from independent video, allowing for exposure, clock uncertainty and scoring ambiguity |
| active | Array of samples, each with ns and counts, the five raw 12-bit joint counts in the same order |
| stationary | Matched stationary samples at precisely the same times and initial posture |

Require an independent timing reference. Do not manufacture synchronization or interpolate across impact. If times cannot be aligned, assess a separately measured latency budget and retain the motion test as inconclusive. The script uses the shortest count difference modulo 4096 and requires two counts or one above the largest observed pre-write discrepancy, whichever is larger. It reports the first qualifying sample and its lead before the lower bound on impact. Sparse samples or baseline noise can obscure motion. Separation from stationary at a single sample is a timing diagnostic only. A noisy joint or unrelated drift can also trigger it. Physical assessment still requires a validated noise floor, command direction, visible paddle motion, clearance, deadline behavior and independent stop. This check cannot authorize any trial.

## Timing on changed rigs

On [CL545](../cl545_recent_table/README.md) the first driven command was issued at the same simulated 167 ms on four drops. The first detected joint separation from stationary preceded contact by 29, 31, 33 and 2 ms. One 30 Hz frame spans 33 ms. Two ordinary control cameras cannot establish the last margin from video alone. Record an independent contact interval and a common clock for samples and writes, and treat overlap with the motion interval as inconclusive. On the fourth release the older controller achieved eight flights despite failing this detection check. Later flight counts cannot establish timely active control of the first contact. Keep the [CL524](../cl524_wrist_exchange/README.md) simulation comparator. None of the new trials verifies a mounted physical racket, clearance, tracking, actuator response or stopping.
