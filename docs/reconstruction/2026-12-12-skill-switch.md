# Table tennis to consecutive paddle bounces

## Wrist-only first drops and longer observation

[TT2340–2349](../../artifacts/tt2340_wrist_drops/README.md) reused the improved TT2256 scan and added depth translation on predicted handle strikes. On four new first drops the table-initialized online controller reached ten on four versus two with frozen updates. Four separate hybrid table revisits matched. Continuing the same wrist drops to 12 seconds gave 26, 39, 35 and 38 consecutive flights. Starting from an assumed 0.8 rebound with the same table encoder timing gave 34, 39, 35 and 38, all still airborne or in play at cutoff. Follow-up runs at 0.8 without the table timing lead reached 34, 38, 4 and 18. Freezing updates while retaining the timing gave 6, 11, 28 and 22. The study tested simulation and a designed bounce skill on a surveyed assembly.

## Returning to the table with the wrist calibration

[TT2250–2259](../../artifacts/tt2250_wrist_table/README.md) reused TT1960 registration on the same assembly in eight fresh table games. Median 1.5, four immediate arm losses. A more accurate scan gave a 20 on one historical opening and no median gain. Earlier table practice used other cameras. The single wrist supplied the registration and live play images in this panel. Interleaved retention with this new scan remains untested.

## New wrist-only dynamics and table retention

[TT2180–2184](../../artifacts/tt2182_gravity_transfer/README.md) measured vertical acceleration from wrist images and carried it with the height response through four fresh simulated physics combinations. Consecutive flights were 13/14/12/3 with carry, 13/7/13/0 on reset and 13/14/10/0 with gravity fixed. First rise mean absolute error was 26.51 mm with carry, 33.51 on reset and 187.92 with a cold rebound estimate. These are follow-up measurements including unqualified flights. All four hybrid table revisits on the same attachment matched exactly. The fourth carried drop ended at 65 commands. Both reset variants survived it despite an initial unqualified rise.

## Does the next drop benefit?

[TT2020–21](../../artifacts/tt2020_second_drop/README.md) carried the previous drop's effective rebound into a new release under the same simulated physics. It reached ten consecutive flights on three of four releases vs two on reset, but rotating estimates between setups reached ten on all four. First-rise error rose to 34.09 mm vs 27.02 mm on reset. Waiting until after the first rise to restore the estimate tied rotated memory on three of four. R with immediate carry earned 12 total awards but the second strike missed a qualifying rise. Only one counted from release.

## Learning rebound from the wrist

[TT1990–92](../../artifacts/tt1991_wrist_rebound/README.md) timed ten table strikes using wrist observations alone and fit nine. Their median effective response of 0.929 replaced the assumed 0.8. First-rise mean error on J/K/L fell from 35 to 13 mm, while errors on flights two through ten rose from 12 to 25 mm. All three reached the cutoff in both conditions. The contact speed estimate ran high on faster table feeds.

[TT2000](../../artifacts/tt2000_height_memory/README.md) corrected the effective response after each observed apex on four fresh simulated releases. On matched later flights, mean error fell from 25.46 to 18.30 mm. Both measured variants reached ten consecutive flights on three of four. Starting the update at 0.5 reached ten once. Fixed 0.8 reached ten on all four. Every role retained table motor timing and tilt correction. The R adaptive trial recorded ten total awards with only four consecutive from release.

## Removing external camera inputs

[TT1960](../../artifacts/tt1960_wrist_registration/README.md) estimated wrist orientation from a removable surveyed target and encoders, with 1.19 px RMS error on three later frames from the same sweep. It matched TT1900's 13, 12 and 13 flights using the earlier externally fitted paddle and rebound priors.

[TT1970](../../artifacts/tt1970_wrist_chain/README.md) replaced the paddle fit with a surveyed kinematic chain and the instructed level home pose. Delay came from a fit to table-tennis encoder and reference records alone. The older table data were generated with other cameras. The actor assumes 0.8 rebound based on previous studies. Three fresh matched releases yielded 13, 14 and 13 verified flights at cutoff. Removing the delay estimate yielded 12, 13 and six. Mean absolute first-rise error fell from 78.89 to 35.02 mm. The externally informed reference achieved 22.20 mm.

[TT1972](../../artifacts/tt1972_wrist_stress/summary.json) tested the same direct player on four more extreme combinations. Online tilt correction and frozen each reached ten on three, including both altered-gravity settings. Different failures mean no reliable adaptation gain. These simulations do not establish transfer to hardware.

## Which table estimates transfer?

[TT1900](../../artifacts/tt1900_wrist_priors/README.md) tested three new simulated releases with different dynamics. Full table calibration reached 13, 12 and 13 verified flights at 4.5 seconds, cold lost the ball after one each. Removing only camera registration reproduced those losses. All used the same designed wrist-only bounce controller and online tilt correction. The earlier table calibration included the external camera. No table gameplay memory or previous bounce records entered the player.

[TT1902](../../artifacts/tt1902_round_rebound/README.md) fixed rebound at 0.8 after seeing the table estimate. Calibrated camera and arm still reached the cutoff on all three, rough camera and arm on none. Using the precise table estimate reduced first-ten height error from 26.89 to 18.89 mm. Survival beyond 4.5 seconds and hardware transfer remain untested on these settings.

## Online centering with one wrist camera

[TT1840](../../artifacts/tt1840_optical_drift/README.md) updates a bounded paddle tilt once per descending optical track after a reversal. The memory retains 90% of the last correction and resets at each drop. With wrist and external cameras, four fresh paired releases reached ten verified flights in 4/4 online vs 1/4 frozen. [Latest correction alone](../../artifacts/tt1842_latest_flight/README.md) also lasted the full 4.5 seconds.

[TT1830](../../artifacts/tt1830_wrist_drift/README.md) tested wrist-only deployment after the original two-camera table calibration. Online reached ten on 4/4 fresh releases vs 2/4 frozen. The first rise stayed identical within each pair. On E and F the player faced new combinations of wind, contact and actuator dynamics. Later TT1832 wrist-only pairs on D and F yielded **44 verified consecutive flights each** at a 15-second cutoff with memory. Latest-only yielded 43 each, also capped. Memory reduced depth errors from 35.98 and 37.32 mm to 10.33 and 10.08 mm. This is a precision improvement. Survival differences at longer durations, cold controls, wrist-only calibration and hardware remain open.

## Does the first-rise gain keep the ball up?

[TT1790](../../artifacts/tt1790_sustained_transfer/README.md) extended play to 4.5 s on two fresh releases under new simulated dynamics. TT1750 reached 14 verified consecutive flights at cutoff on C and five before a rim strike on D. The old table estimate with the same request range reached 13 and seven. The original player reached nine and seven. One drop per profile limits inference. No bounce practice or updates.

[TT1792](../../artifacts/tt1792_drift_controls/README.md) on the same D release, TT1750 drifted from −9 to +84 mm relative to paddle center. Near-still air gave 13 flights at cutoff. Substituting C drive parameters alone gave seven before a rim strike. Test online centering separately from vertical calibration.

## First drops under two unseen combinations of contact and drive settings

[TT1750](../../artifacts/tt1750_changed_contact/README.md) froze the exploratory TT1712 combination and enrolled eight fresh releases across two new settings. The simulator varied ball mass, paddle stiffness, damping, friction, motor gain, torque, armature, polling, delay and play. The controller had no profile identity or bounce practice. With a wrist and external camera, mean absolute first-rise error fell from 41.48 to 24.24 mm. All eight improved, one by only 0.039 mm. [Controls](../../artifacts/tt1753_first_rise_factors/README.md) changing only the estimate or only the minimum requested speed gave 35.10 and 41.09 mm.

Both primary arms produced three consecutive credited flights on every release. Flights two and three improved from 28.20 to 22.84 mm, a 19% reduction against a 20% criterion. These were 76-command tests with a specified task, known ball size and ready pose. They do not measure uncapped runs, learning from bounce rewards or hardware transfer.

[TT1754](../../artifacts/tt1754_wrist_recheck/README.md) wrist-only during the same eight drops improved first-rise error from 34.05 to 15.35 mm with both cameras retained for earlier table calibration. [TT1752](../../artifacts/tt1752_alternating_revisit/README.md) alternated drops and four historical table starts with one player. All 304 drop commands and 1,081 table commands reproduced, including the table learning state. Table scores stayed 1, 1, 1 and 3 under the usual table settings.

## Learning the rebound from both sides of contact

[TT1710](../../artifacts/tt1710_departure_view/README.md) reopened the wrist view two controls after the estimated strike. With a wrist and external camera this recovered both tracks on ten gentle table feeds. [TT1711](../../artifacts/tt1711_separate_flights/README.md) fitting separate flights reduced median absolute error in normal response from .079 to .020. The two estimates were .822 spanning contact and .901 with separate fits.

[TT1712](../../artifacts/tt1712_downward_response/README.md) verified 40 first flights from eight new releases with gusts. The primary combination of .901 and a wider downward speed request improved mean absolute rise error from 37.54 to 24.43 mm but improved only four releases. The .822 estimate plus wider requests improved seven and averaged 19.17 mm. [TT1714](../../artifacts/tt1714_launch_accounting/README.md) measured mean excess launch speed +.199 m/s in the original and −.140 m/s with the primary combination. All shared nominal paddle contact and drive. This exploratory benefit needs replication under different physics. No bounce examples entered the fit.

## Returning the wrist on new approaches

[TT1670](../../artifacts/tt1670_new_approach/README.md) verified 36 table contacts on 12 new feeds. With a wrist and external camera, rolling back on a stereo cue tracked 128/144 final observations within 15 mm including brief forecasts, against 41 in the original pose and 134 held rolled. Mean absolute lateral exit speed was 0.082 m/s vs 0.816 held and 0.016 original. These are calibration strokes.

[TT1671](../../artifacts/tt1671_early_clock/README.md) fit a shoulder response from 202 earlier encoder samples. Mean timing error fell from 10.23 to 8.02 ms. [TT1673](../../artifacts/tt1673_clock_inputs/README.md) substituting an assumed centerline at the same stereo trigger gave 9.14 ms. This still requires stereo.

[TT1672](../../artifacts/tt1672_delay_transfer/README.md) applied the difference in shoulder lag to a multi-joint bounce. On eight new matched first drops with gusts, mean absolute rise error increased from 32.77 to 33.15 mm. Substituting shoulder lag alone gave 37.79 mm. All overshot the 120 mm target. No bounce training preceded those attempts. This test retained nominal contact physics. The unexplained vertical excess under changed actuation remains a stronger target than this lag adjustment.

## Looking around the paddle before touch

[TT1621](../../artifacts/tt1621_roll_transfer/README.md) rotated the initial wrist reference by 0.30 radians on the same corrected wrist and left camera assembly. Across eight new lateral feeds, stereo plus short forecasts tracked the ball within 15 mm on 91/96 final frames vs 18/96 at the old pose. Direct stereo reached 61/96 vs 12/96 and wrist-only detection reached 51/96 vs one. The changed paddle angle introduced sideways velocity.

[TT1623](../../artifacts/tt1623_release_roll/README.md) returned the wrist toward its original angle over five commands when stereo placed the ball beyond y = −0.73 m. On the reused lateral feeds, mean absolute lateral departure speed fell from 0.838 to 0.103 m/s. The original pose gave 0.003 m/s. This is a visibility and control result on simulated table calibration strokes. It still needs evaluation under varied gameplay and transfer to drops.

## Moving table contacts and forecast timing

[TT1570–72](../../artifacts/tt1570_moving_table/README.md) used the corrected wrist and left camera assembly. Adjusting elbow and wrist preserved blade orientation and cleared the camera support. All 12 table contacts replayed. Fitting achieved paddle velocity reduced retrospective mean error from 0.055 to 0.040 m/s on eight held approaches. Restricting the estimate to observations through control 25, 79–219 ms before contact, increased error from 0.042 to 0.048 m/s. Seven of eight held strokes relied on the left camera and a centerline assumption. No new bounce tests or changes to the deployed response.

## Matching impact speed alone did not improve the first bounce

[TT1510](../../artifacts/tt1510_gentle_feed/README.md) recorded 12 centered passive blocks at 1.238–2.075 m/s. Their median optical rebound estimate of 0.77090 was close to the faster TT1066 table estimate of 0.76954. All blocks landed short. [TT1511](../../artifacts/tt1511_table_response/README.md) measured a higher response for the firm paddle than the soft one on all four matched feeds.

[TT1530](../../artifacts/tt1530_feed_transfer/README.md) tested those estimates on four matched releases per setting, without bounce updates. Mean first-rise error increased from 24.5 to 29.0 mm on soft and from 34.2 to 36.0 mm on firm. All 16 native flights exceeded the 120 mm target. Keep TT1066. A moving table stroke could identify how much upward paddle velocity a command actually produces at contact. The feed used two fixed cameras. The drop used wrist plus external, changed drive and gusts, the same paddle setting and nominal ball. Transfer under wholly new physics on one camera assembly remains open.

## Latest evidence on the shared camera assembly

[TT1485](../../artifacts/tt1485_wrist_transfer/README.md) restored the same starting motor for each of eight fresh TT478 games on the corrected wrist assembly. Three trackers each scored 2+, 2+, 2+, 0, 2+, 0, 1, 2+. The plus marks a two-return cap. Reconstructed all 1,572 controls of the cutoff variant from wrist RGB, encoders and public feedback. All three tied. There were two immediate losses per player.

[TT1495](../../artifacts/tt1495_transfer_support/README.md) checked what changes after the latest six oblique-view games. Their 56 returns updated only the table field, which the bouncing player does not read. The impact estimate learned earlier from 320 table strikes at 3.04–5.10 m/s is applied at 1.16–2.17 m/s in 485 recovered optical observations during six bounce trials. Four crossings were unresolved. [TT1496](../../artifacts/tt1496_table_support/README.md) found just one strike in that range among 786 accepted table measurements. It was near the rim. These observations establish a training gap. They cannot establish an impact model error. Test a shared update using centered gentle table impacts with no bounce training and measure matched first-drop performance under unknown dynamics.

## What transferred

The first player recovered the direction of the paddle and the arm response from table tennis. It also learned how fast the ball leaves the face relative to its incoming speed. We supplied a different objective, a horizontal starting posture, a ball drop and a direct return rule. The rule asks for another flight above the paddle. No bounce examples or fitted bounce weights enter the initial checkpoint. The version that reached long runs was designed after inspecting the first, weaker pilot. It can adapt during the very first drop.

- [TT1065](../../artifacts/tt1065_rotary_transfer/summary.json) fitted a rotary arm model to 1,542 previous pairs of encoders and visible paddle markers from [TT395](../../scripts/experimental/tt395_optical_board.py). On 525 held-out observations before the final fit, median center error was 1.05 mm and normal error 1.88°. The body model assumes a pan joint, three coplanar bends and wrist roll. The response to commands comes from [TT653](../../artifacts/tt653_body_feedback/README.md).
- [TT1066](../../artifacts/tt1066_collision_transfer/table_tennis.json) estimated normal restitution of 0.770 from 320 usable approaches in the verified TT905 340. It uses encoders, estimated face pose and optical flight before and after contact. No hidden collision record enters the fit.
- [TT1067](../../scripts/experimental/tt1067_return_skill.py) estimates gravity and relative rebound response from new camera and encoder histories. The first approach asked the arm to follow independent targets for position and tilt. Near the level posture, small vertical changes demand large joint excursions to hold tilt fixed. The heavier and slower arm moved down at several impacts.
- [TT1069](../../scripts/experimental/tt1069_oriented_return.py) uses the measured coupling between tilt and height. A small change in pitch supplies the upward strike. A local inverse at the starting pose turns tilt and lateral requests into five direct joint commands. The learned arm response sets the phase lead. A gravity fit, observed rebound and horizontal drift update the next stroke. No rollout or backpropagation. This is an engineered task rule using shared experience. The player has not learned to invent a new objective or controller unaided.

## What was measured

The [court](../../artifacts/tt1060_bounce_world/README.md) scores individual free flights with at least 45 mm of rise, 65 ms of upward flight and 10 mm clearance after a valid strike. The gripper stays held. The initial ball center is 20–28 cm above the blade with ±12 mm horizontal variation per axis. This is a small near-vertical release range. The desired rise is 12 cm. RGB silhouettes and encoders supply the measurements at 60 Hz. The [wrist-only path](../../scripts/experimental/tt1061_wrist_bounce.py) uses the known 40 mm ball diameter for depth. The two-camera version uses one wrist and one external camera. Both assume calibrated camera geometry. These drops use a different wrist aim from the early table tennis camera study.

**First pilot.** [TT1068](../../artifacts/tt1068_first_switch/summary.json) used external stereo. Three consecutive drops earned 3, 5, 4 in native physics, 1, 1, 1 under load and 7, 3, 7 in the lighter setup. Passive scores were 3, 3, 4 then 3, 3, 3 then 3, 3, 4. Both failures and the response design change matter when interpreting subsequent results.

**After the controller change.** [TT1070](../../artifacts/tt1070_wrist_switch/summary.json) used three different releases per condition. Memory carried over drops within each setting. Both cameras survived all nine seven-second caps. Wrist alone survived seven and ended the other two at two and three bounces. An [independent audit](../../artifacts/tt1063_bounce_replay/README.md) reproduced RGB, command and flight evidence on eleven selected trials including both first loaded drops.

**Previously unplayed physics.** [TT1071](../../artifacts/tt1071_unseen_switch/summary.json) used one matched new release per configuration. Each run started with table tennis experience alone. The controller never receives the [physics settings](../../artifacts/tt1075_held_physics/README.md). Researchers could see the benchmark specifications. All use one MuJoCo model family. A plus sign denotes play still in progress at the 40-second limit.

| Simulated equipment | Wrist and exterior | Wrist alone |
|---|---:|---:|
| Worn, Earth gravity, 16.7 ms motor delay | 129+ | 128+ |
| Stiff, 1.19 g, 12.5 ms motor delay | 140+ | 53 |

[TT1073](../../artifacts/tt1073_transfer_witness/summary.json) independently reissued commands, reconstructed contact and free-flight awards and checked geometry at solver frequency. TT1071 also reconstructed commands from all recorded public observations. The long physics replay did not rerender RGB. All early runs inherit [an overlap](../../artifacts/tt1062_bounce_optics/README.md) of the blade and adjacent jaw. The original TT905 clearance audit covers nonadjacent parts only. [TT1064](../../artifacts/tt1064_clear_grasp/README.md) spaced the blade another 6 mm from the jaw, kept the same weld, recomputed inertia and reproduced 22 bounces in each of two shorter loaded trials with at least 2.53 mm clearance at that attachment.

**Corrected attachment.** [TT1090](../../artifacts/tt1090_clear_switch/README.md) preserved the previous player and extended the neck on the actual simulated paddle. In three new paired drops under each previously played condition, wrist alone reached 127+ and 141+ on the 40-second tests. Both cameras reached 129+ and 140+. At seven seconds the ball was still up on five of six wrist-only drops and all six with the extra camera. Every one of the 704 counted flights was verified under command reissue with at least 2.51 mm clearance at the mounting. Results assume synchronized 60 Hz observations and do not yet address slower consumer cameras.

**Controls.** [TT1072](../../artifacts/tt1072_switch_controls/summary.json) compares survival over the first 210 commands of two releases in each development setting. Each surviving first drop continued to 420 commands before memory passed to the second. All six trained and all six frozen trials survived the comparison. With the fitted arm but a neutral collision coefficient only one survived. A simple nominal arm with no learned lag or prior experience survived five. A stationary paddle survived zero. The two required gains over cold and over frozen were absent. These results support effectiveness under the specific tests. They do not establish a reliable learning speed advantage over simple controllers.

## What happens when the camera stays on the same bracket?

The long runs above used a wrist aimed for the bounce task. The [common fixture](../../artifacts/tt1057_clear_fixture/README.md) uses the same opaque 134° wrist and optional left external camera for both tasks, on the corrected paddle. [TT1059](../../artifacts/tt1059_shared_calibration/README.md) learned orientation from two table tennis sequences. Wrist-only deployment then earned one legal table return on two short historical starts and seven bounces on one drop. The initial angle guess earned zero and one. With the second camera, learning gave three legal returns and four bounces, against zero and four with the guess. The last four were passive rebounds with zero usable paired detections.

[TT1110](../../artifacts/tt1110_common_body/README.md) used the gentler [depth rule](../../artifacts/tt1095_depth_feedback/README.md). Increasing practice from two to eight table tennis sequences reduced installation error from 0.342° to 0.035°. Wrist-only seven-second survival increased from 1/4 to 3/4. On [eight further drops](../../artifacts/tt1111_optical_reuse/README.md) the comparison reversed from 4/8 to 1/8. [Restoring the external camera](../../artifacts/tt1113_common_pair/README.md) yielded 2/8 and 4/8 on those same drops. More accurate orientation alone did not solve the task.

Every loss with the longer calibration in the second set ended at the handle. [TT1114](../../artifacts/tt1114_usable_face/README.md) shifted the goal 16.34 mm along the face and tracked the paddle's motion with the fitted arm. Both views survived the same two selected worn drops that had defeated them.

## Slower images and within-drop learning

A separate [30 Hz test](../../artifacts/tt1092_camera_delay/summary.json) on the corrected 124° setup delayed the wrist image by 33 ms. All six trials ended early. Acting from two sightings and fitting flight with acquisition timestamps improved performance. In [TT1094](../../artifacts/tt1094_sparse_controls/README.md) on eight additional drops, the capture-time corrected model survived two and the cold model zero. Its originally reported frozen control allowed a temporary gravity fit. [Strictly frozen](../../artifacts/tt1112_strict_frozen/README.md) estimates survived six.

A [new rebound estimator](../../artifacts/tt1116_rebound_history/README.md) reduced the absolute vertical velocity error from 117 to 84 mm/s on the same recorded motions. Across the combined fourteen historical starts it survived ten, compared with [eleven strictly frozen](../../artifacts/tt1118_strict_pairs/README.md) and zero cold. All four online losses involved the handle. This supports using the table tennis priors in this implementation. There is still no reliable advantage from updating during a drop.

## A single mount across tasks

The [shared player](../../scripts/experimental/so101_shared_camera.py) takes wrist RGB, optional left RGB, encoders, reference and public scores. [TT1150](../../artifacts/tt1150_shared_player/README.md) reproduced both first drops and the first post-reload table games against a control skipping bounce. Table memory survives the named task change. These are distinct motor routines. The bouncing controller was designed using earlier simulation pilots and starts each measured release with table-derived registration, arm response, delay and rebound priors. It assumes a known ball size and a modest initial drop over the paddle.

[TT1125](../../artifacts/tt1125_face_transfer/README.md) survived all eight matched seven-second trials per view on two known settings. [TT1145](../../artifacts/tt1145_unseen_dynamics/README.md) added held and quantized inputs, backlash, actuator lag and varying airflow. [TT1146](../../artifacts/tt1146_long_wrist/README.md) verified first wrist-only drops from table priors on two new releases in those settings. The online player earned **125 and 126** at 40 seconds. The fixed player earned 38 and 116, reaching the cap only on the second. A generic arm model retaining learned camera registration earned one on each. [TT1147](../../artifacts/tt1147_geared_pairs/README.md) found equal survival in four more matched 20-second drops, three each. This supports useful prior knowledge in simulation. It leaves the marginal survival gain from online adaptation uncertain. All tests still use MuJoCo.

[TT1170](../../artifacts/tt1170_shared_streaks/README.md) exposes the tradeoff on that same corrected 134° assembly. Median complete table streak was 4 for left plus wrist over eight starts, and 0.5 on wrist alone before stopping at four starts. [Historical capped controls](../../artifacts/tt1175_camera_controls/README.md) earned 23/32 with left plus wrist and 32/32 with stationary stereo on the same body. A separate corrected 57° hybrid setup earned 32/32. Position estimates on the shared body had median errors of 6.92 and 1.19 mm for the moving pair and stationary stereo. [TT1126](../../artifacts/tt1126_wrist_fresh/README.md) on a different 57° wrist setup and roster reached a median of 3.5 with no immediate loss across eight starts. No shared camera configuration has qualified on both tasks.

## Retention

[TT1074](../../artifacts/tt1074_revisit/summary.json) started immediately after the TT905 340, reconstructed 2,400 commands and 129 updates against the archived two-camera worn-arm observations, then saved and loaded both memories. On switching back to the original table tennis camera rig and court, the same player reproduced all 2,716 controls, native events, 27 returns and ending table memory in the next historical game. The bounce estimates stayed unchanged. This checks isolated memory retention. The initial check used the table action stride for both tasks and found a one-unit floating-point discrepancy. Using each task's public stride restored exact parity.

[Player](../../scripts/experimental/so101_return_tasks.py) accepts an explicit task at episode boundaries. Use the Python environment in the repository, with the repository and src on PYTHONPATH. The default table memory is the end of TT905. The player loads the table tennis body and collision fits separately and checks their hashes on restore.

```python
from pathlib import Path
from scripts.experimental.so101_return_tasks import Player
from scripts.experimental.tt1060_bounce_world import CENTER, RISE
from scripts.experimental.tt1061_wrist_bounce import WristWorld
from scripts.experimental.tt1064_clear_grasp import longer_neck

with longer_neck():
    world = WristWorld(view='wrist')
try:
    player = Player(world.limits, CENTER, RISE)
    world.reset(42)
    player.begin('bounce')
    for _ in range(420):
        if world.step(player.step(*world.observe())):
            break
    print(world.score, world.reason)
    player.save(Path('return-memory.json'))
    player.begin('table')
finally:
    world.close()
```

For table tennis, feed observations and public events as documented for [TT937](../../artifacts/tt937_public_player/README.md). For bouncing no hidden referee events are supplied. This is a research interface for simulation. Real-arm success, gripper fit under load, sensing and communication latency, actuator variation and robustness over arbitrary releases remain unverified.

## Oblique wrist views and first drops on the shared assembly

[TT1265](../../scripts/experimental/tt1265_oblique.py) accepts elongated wrist silhouettes when fully visible and uses the external ray near the bounce. [TT1266](../../artifacts/tt1266_oblique_pilot/summary.json) reduced median position error from 6.92 to 3.89 mm and the 90th percentile from 52.70 to 23.16 mm on 135 matched ticks. In [six fresh TT478 games](../../artifacts/tt1290_oblique_streaks/README.md), the revised tracker earned 1, 6, 15, 5, 17, 12 compared with 5, 6, 9, 9, 3, 3. Median rose from 5.5 to 9. The final two starts account for the aggregate gain. [Replay](../../artifacts/tt1291_oblique_witness/README.md) verified 10,098 commands and 91/91 opponent replies.

[TT1295](../../artifacts/tt1295_coupled_shift/README.md) switched from that table history to an unseen combination of changed ball mass, contact response, drive and wind. The same first drop produced 31 bounces with either camera arrangement and 27 frozen. All reached ten seconds. The nominal-arm ablation lost both after one bounce. This tests an engineered skill with transferred camera, body and impact knowledge under simulated dynamics. No physical arm has been tested.

[TT1297](../../artifacts/tt1297_height_pairs/README.md) failed a strict first-flight equality check because the paddle moved after launch. [TT1298](../../artifacts/tt1298_apex_check/README.md) repeated on four new wrist releases, requiring identical launch and ball flight while allowing the paddle to move differently after launch. Updating online cut mean absolute error from the requested 120 mm rise from 39.9 to 22.8 mm over the first 15 flights, improving every pair. Survival remained tied. [TT1296](../../artifacts/tt1296_shared_revisit/README.md) matched 1,081 subsequent table commands with and without the hybrid drop. The four historical mixed games scored 1, 1, 1, 3. Task memory survived the switch. Broad play remains weak.

## Which online update matters?

[TT1320](../../artifacts/tt1320_soft_rebound/README.md) tested a lighter ball and more damped impact on the same drive. The general online player could update gravity before its first hit. Despite identical first ball flights, three of four pairs had differing commands before launch. The alignment check correctly prevented a pass.

[TT1321](../../artifacts/tt1321_rebound_only/README.md) froze the gravity and aim bias estimates in both players. One updated only its estimate of rebound from wrist observations. On four different releases all initial commands through launch and initial rises matched. Online height error was lower on every pair. Mean error from the requested 120 mm rise fell from 25.4 to 16.8 mm. All eight trials lasted the full seven seconds. This isolates a benefit of learning from the first few impacts under changed dynamics. It does not show a survival advantage or validate the physical hardware.

## Moving the arm to see the next shot

[TT1345](../../artifacts/tt1345_wrist_history/summary.json) rendered all 626 original commands on the shared 134° wrist setup. Only 68 of 103 approach ticks supplied a track. A separate roll adjustment and the TT1123 estimator each reproduced the same 0, 1, 1, 0 returns as the historical comparison. [TT1349](../../artifacts/tt1349_wrist_trial/summary.json) used public image visibility to learn a waiting pose. Adding 0.15 rad pan and 0.15 rad wrist roll increased practice sightings from 38/52 to 51/52. On four matched first approaches, available estimates rose from 55/70 to 67/70. Median position error among available estimates increased from 13.23 to 20.54 mm and velocity error from 0.140 to 0.319 m/s. These sets of observations differ. The historical pilot earned 1, 1, 1, 0, so the opening gain did not extend the rally. Keep this pose experimental.

## A moving single-camera track through the bounce

[TT1371–72](../../artifacts/tt1372_plane_review/README.md) constrained the wrist ray using flight and table bounce geometry on the corrected 134° assembly. The same 99 historical ticks improved from 25.69 to 10.17 mm median position error and 0.438 to 0.097 m/s velocity error. [TT1374](../../artifacts/tt1374_plane_pairs/README.md) found a similar position gain on four other historical openings, from 29.15 to 13.77 mm on 56 common ticks. Coverage increased to 63 of 71. The 90th percentile position error rose to 127 mm, with large errors concentrated on one launch. Both controllers earned four returns under a two-return cap on these additional games. Native replay reproduced all 2,846 commands across 16 games. There is no new real-arm evidence. Retain the earlier bouncing and return-to-table controls.

## Keeping the bounce estimate during a wrist occlusion

[TT1415–19](../../artifacts/tt1417_tail_review/README.md) found a case where the ray history expired while the last valid estimate was still in use. The fallback tracked a descent after the ball bounced. Synchronizing the history and fit lifetime reduced 90th-percentile error from 167 to 62 mm over 92 matched historical incoming ticks. Availability rose to 101/107. In four historical live starts with a two-return cap the player earned two returns against four previously. One previously successful start changed command at a new estimate with 83 mm error. Distinguish retaining trajectory evidence internally from acting on a prediction during occlusion. No change to the default tracker or the prior bounce transfer results.

## Internal visual memory and control reliability

[TT1440–44](../../artifacts/tt1441_retained_play/README.md) kept ray support up to 240 ms but restored the 145 ms limit for supplying the predicted track. The four historical wrist games recovered the previous 0, 2+, 2+, 0 scores. On 6910, eight native runs varied all three old estimates sent to the motor. Delivering the 183 ms old estimate at tick 83 turned every matched two-return result into zero, independent of the two earlier estimates. This is evidence on one inspected approach.

[TT1445](../../artifacts/tt1445_launch_error/README.md) fed wrist-observed launch errors into effective rebound estimates. On flights two through five, mean height error changed from 12.2 to 18.2 mm in soft physics and 18.0 to 16.1 mm in firm physics. All eight trials survived five flights. The prior controllers differed across conditions. The new method beat frozen settings on seven of eight releases but missed its comparison against both earlier online methods. No real-arm inference.
