# From CL694 to a physical paddle

[Shared learner handoff](../../docs/reconstruction/REAL_BOUNCING_TRANSFER.md) ·
[Study index](STUDIES.md) · [Latest physical traces](desk65/README.md)

[Live setup and first measurement](../../REAL_BOUNCING.md) ·
[Original table replay](../../scripts/continual/real_bouncing.py) ·
[Goal adaptation](../../scripts/continual/bounce_goal.py)

## Current physical baseline

[Reactive 8](../../Bounce-Reactive.cmd) runs the CL694-based learner with
camera and joint feedback, direct verified position targets and task-specific
stroke shaping. [Desk 65](desk65/README.md) covers eight activations and
two paired recordings. Both recordings show a lift followed by a plateau.
The phase observer dropped the approach even though the main tracker
still had a ball position. No sustained active bouncing has been verified.

## Earlier shadow and measurement tools

The local monitor runs both USB cameras and lets the operator compare two
shadow policies on a common stream. The CL694 prior comes from 22 strokes
of the first eight completed games of CL651 carry/live-3 under the CL683
pooling rule. The goal variant steers toward the original center and
adjusts its drive toward a 16 cm rise. Optical flight, goal updates and
joint learning are separate. A predicted ball position, proposed movement
or simulator counterfactual cannot certify a physical action.

The physical measurement and single-drop tools use the Sandbox controller
library and the monitor's numeric camera tracks. They can log achieved movement,
verified targets and optical measurements in an attended session. No learned policy has
bounced the physical ball here. Control of a different arm is unverified.

## Evidence and decisions

[Desk 64](desk64/README.md) evaluated the new opening and reload offline
on [Reactive 7](desk63/README.md) observations. [Desk 62](desk62/README.md)
documents the carried-ball trigger and lost return. [Desk 61](desk61/README.md)
and [Desk 60](desk60/README.md) separate first movement from peak velocity.
[Desk 59](desk59/README.md) covers the black-face grip and measured feedback.
[Desk 58](desk58/README.md) covers output limits, stronger lifts and reset.

[Desk 57](desk57/README.md) checks matching motion in dim patches
before starting a stroke. Simulated false starts fell from 70 to 7
in 432 held motions. It also missed 24 additional releases in 432
paired drops. Ready now uses the immediate check.

[Desk 56](desk56/README.md) measures simulated paddle travel when
the ball moves down in a hand. The experimental contour check cut
false starts from 58 to 13 in 288 non-drops. It still missed the
largest movement. The live profile remains unchanged.

[Desk 55](desk55/README.md) tests an opening wrist adjustment learned
from archived motor response and the previous second-step proposal.
It gained three repeats and lost none in 176 simulated drops versus
Ready, with one gain over freezing. The live profile stays unchanged.

[Desk 54](desk54/README.md) tests updating the pitch correction
during each stroke. With independent histories it returned home after
two assisted hits on 74 of 192 simulated drops versus 72 for Ready.
It missed one more repeat under grip changes and left the opening
lift unresolved. Keep the current Ready profile.

[Desk 53](desk53/README.md) checks several regions around the ball
for fingers moving with it. On two new rendered panels this cut false
starts from 133 to 22 in 864 non-drops, with 13 fewer detections in
384 drops. It lost one repeat return in 80 new attempts with independent
learning histories. Only post-hold replay uses this check in Ready.

[Desk 52](desk52/README.md) models a person aiming at the ring in
both image dimensions. On 80 fresh draws with 13° camera roll,
correcting both the ring and tracker increased simulated repeat
returns from 22 to 33. Alignment alone raised false triggers in
the hand challenge. Only a post-hold comparison runs in Ready.

[Desk 51](desk51/README.md) tested predicting long camera gaps during
idle readback. Repeat returns stayed at 34/96 with independent histories.
Changing a rendered background also shifted the drop guide. A new replay
fixes the original heights to separate that effect. At 20 FPS the new
guide heights increased starts from 32 to 44 of 48 but reduced repeat
returns from 14 to seven. Ready is unchanged.

[Desk 50](desk50/README.md) separated recorded frame cadence from
shutter duration, delivery and modeled wrist delay. On the same 128
draws, shorter exposure and delivery at 20 FPS raised repeat returns
from 19 to 41. A paired release cue improved repeats on 96 new draws
but still fired on some carried balls. Ready compares it after hold
only. Physical camera delay and repeated bouncing remain unverified.

[Desk 49](desk49/README.md) tested changing the starting angle for
the next lift. On 144 matched rendered drops, the encoder adjustment
reduced along-arm error from 45 to 42 mm on common third approaches.
It also cost six upward second hits and three repeat returns. In the
clearest of four archived physical attempts the wrist moved while
shoulder and elbow showed no travel. Ready remains unchanged.

[Desk 48](desk48/README.md) restored Ready's lift response history
to the comparison. On the same 384 rendered attempts as Desk 47,
the new paddle selector got 151 repeat returns versus 146 for the
old one. A simulated wrist-roll adjustment reduced lateral drift but
did not increase repeat returns with identical starting histories.
Ready compares it only after hold. The correction below also applies
to the response history omitted from the Desk 44–46 pose and release
simulations. Their original results stay attached to those setups.

[Desk 47](desk47/README.md) corrected large paddle-position errors
when an irregular red object was larger than the visible blade.
Ready now checks competing rims. On two fresh sets of 192 simulated
drops, repeat returns rose from 75 to 80 at matched delay and from
72 to 75 on a second background. A larger red decoy can still win.
The local search for a missing ball added false starts and stays offline.

[Desk 46](desk46/README.md) compared two-camera blur and hand motion
against Ready. False starts fell from 42 to 24 in 432 rendered
non-release challenges. On 192 fresh simulated drops with matched
processing delay, both got 64 repeat returns. Both missed five of
24 first releases after a camera turn. Ready keeps its current trigger
and compares the new rule after hold without recording video.

[Desk 45](desk45/README.md) tested the relationship between measured
joint movement and visible paddle rotation on archived hand-guided
movements. On 432 new simulated drops, the revised pose adjustment
got 218 repeat returns and 58 three-hit returns versus 216 and 59
with Desk 44. All five missed triggers immediately after changing the
simulated camera pose were at 20 FPS. Ready records measured optical
response after hold. The pose adjustment stays offline.

[Desk 44](desk44/README.md) estimated one component of paddle tilt and
sideways rebound from ordinary drops and encoder readings. Adjusting
the simulated starting angle increased three-hit returns from 67 to 90
over 760 fresh attempts. Including a moving-camera follow-up, the
512 rendered attempts gave 208 repeat returns versus 209 with Ready
and 53 three-hit returns versus 44. Ready logs now retain detected
blade outlines for later analysis. Live joint commands stay unchanged.

[Desk 43](desk43/README.md) tested delaying the shoulder and elbow
using their learned responses. With Desk 42's second lift, repeat
returns rose from 119 to 145 on 472 fresh simulated attempts. Three-hit
returns fell from 30 to 26. In a separate simulated comparison, an
initially level paddle increased three-hit returns from 19 to 35 in
240 attempts. Estimating the face angle relative to gravity from an
ordinary drop remains open. Ready is unchanged.

[Desk 42](desk42/README.md) found that even the best sampled wrist
speeds produced at most 33.3 mm of rise at the same second impacts in
48 low-rebound simulations. A revised lift schedule improved repeat
returns from 115 to 126 on 452 new simulated drops. It had no effect
on the wrist fits and three-hit returns fell from 22 to 20 overall.
It stays offline.

[Desk 41](desk41/README.md) uses a recent rise in either camera to
cue the second lift. The current version improved repeat returns
from 178 to 183 on 480 simulated drops after the Desk 42 replay
correction. In the 48 low-rebound wrist
trials the best rise after a second hit measured only 29.2 mm.
None met the 45 mm repeat criterion.

[Desk 40](desk40/README.md) isolates the contribution of previous
drops. Ready and the frozen table inverse both achieved 49 repeat
returns in 120 rendered trials. Clearing the last lift response
reduced three-hit returns from 12 to 3. The saved physical inverse
changed commands but no repeat outcomes on 272 simulated first drops.

[Desk 39](desk39/README.md) checks sudden tracking jumps and uses
color blur for earlier release on slow arms. False starts dropped
from 354 to 46 on 400 simulated holds with a lower distractor.
Across 312 rendered drops, first upward hits rose from 161 to 166
and repeat returns from 110 to 112 at matched timing. Adding 1 ms
of table processing on the varied panel erased the repeat gain.
Fast hand lowering still causes false starts.

[Desk 38](desk38/README.md) reuses the opening lift after a visible
rise on slow arms. In 624 simulated attempts, two assisted hits and
a settled return rose from 237 to 265. Only three extra successes
came from the 224 rendered attempts. Rotating the learner's action
labels tied or beat it on aggregate in the separate wrist comparison.
The next hardware logs will distinguish requested and applied output caps.

[Desk 37](desk37/README.md) recovers travel on later descents after
measured upward motion. In 672 simulated attempts, three assisted
hits with a settled return rose from 45 to 56 and two-hit returns
from 246 to 249. The online and frozen inverses tied on repeats
in matched controls. The extra recovery never engaged in the initial
50 wrist-only trials. Slow drive response remains unresolved.

[Desk 36](desk36/README.md) checks one more camera frame when the
fingers appear to descend with the ball. In 960 rendered quick
lowerings, false starts fell from 305 to 229. In 360 simulated
drops, detected releases rose from 304 to 307. Both controllers
scored 139 attempts with two assisted hits and a settled return.

[Desk 35](desk35/README.md) adds a short return toward the starting
pitch targets after release. On 240 fresh offline drops, three
assisted hits with a settled return rose from 13 to 25. Two-hit
returns rose from 114 to 121, with no net improvement on camera turns.
Repeated physical hits remain unverified.

[Desk 34](desk34/README.md) uses joint feedback to split tilt corrections
after the ball rises. Ready gained five repeat-and-return successes
without displacing any on 240 rendered attempts. The fixed alternative
was close on the shared tests. No physical bounce was verified.

[Desk 33](desk33/README.md) compares motion above the ball with
the apparent descent. False starts during simulated quick lowering
fell from 59 to 16 in 64 trials using four grip images. Free drops
with a stationary hand stayed at 59 detections. Following the ball
down by hand cost eight detections.

[Desk 32](desk32/README.md) fits visible paddle arcs when nearby
red objects distort the full outline. On 96 rendered drops with
recorded camera timing, estimates within five pixels increased from
52 to 84 and repeats with recovery from 30 to 36. Frozen scored 37.
Quick hand-lowering still often looks like a release.

[Desk 31](desk31/README.md) shows how often the online inverse
changes a lift proposal in Ready. Delaying feedback credit by two
samples improved reconstruction of larger commands in simulation.
It tied the frozen inverse at 20 repeats with recovery on 96 rendered
drops and stays offline.

[Desk 30](desk30/README.md) extends the lower-ring suggestion to
additional ball colors and explains low holds while waiting. With the
top of the wrist view clipped and a saved room background, detected
releases rose from 34 to 63 in 96 simulated attempts. Repeats with
recovery rose from 17 to 23. The frozen inverse also scored 23.

[Desk 29](desk29/README.md) reports how much of the peak lift was
already present at predicted ball arrival. With a camera turn and
varied delay the median absolute height error was 1.04 mm on 95
simulated estimates. Scaling the table reflex using measured joint
response tied Ready on rendered drops and remains offline.

[Desk 28](desk28/README.md) keeps a steady ball tracked across the
old nine-second wait limit and records untriggered holds locally.
A wrist cue recovered one archived miss but increased false starts
on hand movements. It stayed offline. Across 192 rendered attempts,
11 extra starts yielded one additional repeat with recovery.

[Desk 27](desk27/README.md) estimates camera lag after a drop from
registered blade motion and measured joints. In 354 simulated
activations the estimator returned 99 fits, all within 20 ms of the
modeled delay. Reusing that estimate for the next stroke did no
better than a frame-rate adjustment. In a separate 192-draw experiment,
halving added drive lag raised repeats with recovery from 82 to 96.
Doubling speed and acceleration together reduced them to 74. No motor
setting or timing rule changed.

[Desk 26](desk26/README.md) matches ball colors across both cameras
during the normal Ready hold. With four simulated alternatives to orange
on a saved room background, it detected 69 of 96 drops and scored 28
repeats with recovery. The orange-only detector missed all 96. A frozen
inverse with the same new vision scored 29 repeats. These tests show
a perception gain. Repeated physical bounces remain unverified.

[Desk 25](desk25/README.md) updates table camera registration for
simultaneous tilt and exposure changes. With a saved room image and
a simulated camera turn, repeats with recovery rose from 65 to 71 on
216 drops. Reference changes ended 12 attempts previously and zero
with the update. Stationary comparisons tied at 22 of 72. The motor
still needs a visible blade, a steady hold and a detectable release.

[Desk 24](desk24/README.md) found one sustained elbow target change
with flat feedback in four earlier arm logs. The practice window now
reports such intervals after a stroke. Reducing outstanding lift after
the ball rose scored 74 vs 71 repeats with recovery on numeric marks
but 46 vs 53 on rendered cameras. Ready keeps its previous motor.

[Desk 23](desk23/README.md) adapts the visible drop suggestion when
the wrist loses the top of the drop area. In 147 rendered trials with
a shifted wrist view, following the lower ring increased releases from
75 to 138 and repeats with recovery from 22 to 45. With a normal wrist
view it rarely moved. The release detector stays unchanged.

[Desk 22](desk22/README.md) estimates time to peak lift from the motor
response bank and retimes strokes after a visible rise. Ready achieved
78 vs 69 repeats with recovery on 192 simulated attempts and 50 vs 45
on 144 rendered attempts. A frozen inverse with the same timing scored
79 and 47. The first contact remains difficult at 20 FPS.

[Desk 21](desk21/README.md) separates motor prediction from bounce
performance. In 192 simulated attempts current Ready achieved 79
repeats with recovery versus 62 frozen and 78 with only the endpoint
exposure term at readout. Retaining joint response estimates improved
early forecasts but hurt the first attempt after changing drives.
Using them to slow the downward stroke lost two repeats in a fresh
comparison. The experiments stay offline.

[Desk 20](desk20/README.md) learns a local wrist height scale after
release. On 180 rendered trials, active control at second contact
rose from 84 to 104 and repeat with recovery from 31 to 37. A
comparison using the wrist only to confirm visibility tied at 37.
The new behavior does not change the release detector.

[Desk 19](desk19/README.md) times idle feedback reads to predictable
table frame arrivals. In 192 rendered trials with saved camera clocks,
activation advanced by 5.9 ms on average and repeats with recovery
rose from 44 to 48. The 20 FPS cases tied at six. Irregular synthetic
timing cost two repeats on a separate 104 trials. Ready keeps the same
release rule, active cadence and return.

[Desk 18](desk18/README.md) replays two recorded camera clocks and
separates image processing, delivery and drive delay. Ready uses an
equivalent red mask that saved about 4 ms per table image offline.
That saving alone left repeats with recovery at 9/55 in rendered
trials. Earlier release cues and variable polling remain experiments.

[Desk 17](desk17/README.md) compares both the table and updated inverse
on each desk read. Ready keeps the proposal favoring lift on each of
the three pitch joints before the existing shaping and limits. Repeats
with recovery increased from 119 to 128 on 336 selection draws and
from 127 to 128 on 352 fresh draws with reversed drive order. Edge
losses increased. The simulated camera tests tied at 30 repeats in
131 drops. No devices were connected for these tests.

[Desk 16](desk16/README.md) found that the initial grip angle explained
more simulated edge losses than horizontal paddle travel. Projected
sideways motion flagged 22 of 106 early edge losses on numeric inputs
and one of 16 on rendered inputs. The shifted guide improved repeat
counts on one desk background but lost ground on synthetic scenes.
The frozen table inverse also beat the online inverse in the matched
forecast trials. These diagnostics stay offline.

[Desk 15](desk15/README.md) found that the six selected physical
recordings suggest only 9–14 cm clearance from apparent ball size.
Ready now shows a camera-relative drop ring and retains the orange
track through short jumps to smaller background objects. Across 49
simulations of low starts versus guided drops, upward first contacts
increased from six to 22 and repeats with recovery from one to five.
More balls went off the edge. Real release heights remain uncertain.

[Desk 14](desk14/README.md) closes the simulation loop through rendered
table exposures. Real desk backgrounds make a useful stress test.
Searching locally for a washed-out ball and projecting recent descent
through part of an exposure improved repeats with recovery from 10 to
18 of 96 drops. Both policies detected 75 releases. On 36 separate
synthetic scenes, restarting each drop or freezing the inverse scored
nine repeats versus seven with continual learning. Motor credit and
real release acquisition remain open.

[Desk 13](desk13/README.md) adds a steady hold before **Drop now** and
checks for descent using both camera buffers after every encoder read.
False starts fell from 332 to zero in 1,680 simulated negative trials.
Repeats with return rose from 55 to 57 of 192 general drops and from 47
to 48 of 160 slow drives. Both detectors caught only two of six selected
archived physical drops. No new hardware test was run.

[Desk 12](desk12/README.md) learned to predict pending pitch travel
separately for the shoulder, elbow and wrist. Changing reversals based
on those forecasts cost six repeats with return in 160 fresh slow-drive
simulations. Keep Ready unchanged. In 57 of 81 missed upward first hits
on the general set, detection left less time than the simulated drive
delay. Test earlier optical acquisition next.

[Desk 11](desk11/README.md) compares actual motor proposals with frozen
readouts. Learning changed one of 50 active proposals by at least one
encoder count in the older four physical logs. Advancing the predicted
arrival after a visible rise and conditioning trust on the previous
stroke improved repeats with return from 51 to 59 of 192 simulated drops
and from 36 to 43 of 160 slow drives. Rotating the joint labels scored
63 and 47. The value of correct motor credit remains unresolved.

[Desk 10](desk10/README.md) corrects the starting reference used to
calculate the first learned joint increment under load. Repeated assisted
rises with recovery improved from 28 to 41 of 192 simulated drops. A
frozen table motor with the same correction also scored 41. In a separate
192-drop test, refreshing the camera snapshot during encoder readback for
sluggish drives raised repeats with recovery from 41 to 47. The additional
inverse timing shift remains experimental.

[Desk 09](desk09/README.md) removes duplicate detection and JPEG conversion
from local Ready. In archived replay, median table processing took about
9 ms. In 96 simulated drops with those timing budgets, upward first
contacts rose from 22 to 42. Repeats with return rose from 12 to 17 with
table memory and from 14 to 15 with saved motor memory.

[Desk 08](desk08/README.md) models the offset between held and commanded
poses. Ready uses it to shorten the backswing under load. In 96 new
simulation drops, repeats with return moved from 18 to 19. The wider
encoder correction hurt transfer from saved motor memory.

[Desk 07](desk07/README.md) tests directional load and runs the actual
return controller on the fake bus. Shortening the backswing raised
successful returns from 162 to 187 of 187 detected simulated drops.
Wrist-only lift still struggled to sustain height.

[Desk 06](desk06/README.md) uses measured early pitch travel to adjust
the following stroke. On 224 simulated drops, 48 had two assisted rises
versus 40 previously and 46 with a frozen motor. Slow drives still struggle.

[Desk 05](desk05/README.md) corrects small table camera movements
without a survey. During simulated turns, the saved learner remained
active at second contact on 25 of 32 drops versus nine without correction.

[Desk 04](desk04/README.md) added an estimate of visible ball arcs.
Adjusting the next stroke from apparent rise improved target heights
on fresh starts but gave mixed results with saved motor memory.
Only the measurement runs in the practice window.

[Desk 03](desk03/README.md) tested a finite blade and delayed drives.
Starting from a level face helped the fast simulated arm. The slow
profile missed all 16 first lifts. The correction remains offline.

[Desk 02](desk02/README.md) recovered 174 of 182 stationary table
sightings in a dark physical scene. Simulated release detection improved
from 30 to 48 of 48 trials. Moving physical balls remain unverified.

[Desk 01](desk01/README.md) starts from a visible blade and ball without
a camera survey. Earlier response improved upward timing in the vertical
simulator. The shifted online motor tied unshifted on in-band rises and
lost to original CL694. Physical bouncing remains unverified.

| Study | Main result | Decision |
| --- | --- | --- |
| [Body 01](body01/README.md) | Early absolute encoder forecasts improved. First command effect failed. | Test longer effects. |
| [Vision 01](vision01/README.md) | Image curvature and a measured reversal give a local scale and level. | Limit to short stationary views. |
| [Vision 02](vision02/README.md) | CL694 crossing error 80.9 to 14.2 px. Fixed reflection 14.7. | Show forecasts distinctly. |
| [Control 01](control01/README.md) | 191 vs 158 qualified simulated flights. Frozen motor 188. Steering alone 194. | Retain steering. No strong motor-learning claim. |
| [Vision 03](vision03/README.md) | Probing registered simulated fixed views. Moved-view median 17.5 mm missed the target. | Test the moving wrist. |
| [Vision 04](vision04/README.md) | 64 vs 51 flights with wrist fusion. Benefit on one seed only. | Investigate clipped sightings and lens bias. |
| [Control 02](control02/README.md) | 20 Hz projection recovered 52 of 65 flights at 50 ms. | Measure actual end-to-end delay. |
| [Control 03](control03/README.md) | Actual exposure time helps more at 83 ms, less at 50 ms. | Keep both timing controls. |
| [Body 02](body02/README.md) | Actual-issuance inverse scored 178 vs 188 frozen. | Keep updates isolated. |
| [Body 03](body03/README.md) | Six-command action effects beat zero. Online refitting degraded the prior. | Keep the fitted comparator. |
| [Vision 05](vision05/README.md) | Smoothing timestamps helped delayed delivery and hurt irregular exposure. | Retain both clocks. |
| [Vision 06](vision06/README.md) | Prior optical errors selected the better clock in switching synthetic streams. | Compare on real tracks offline. |
| [Body 04](body04/README.md) | Real step forecasts at 200 ms improved from .349° frozen to .340° online. The loaded subset got worse. | Test continuous retargets separately. |
| [Body 05](body05/README.md) | LeLab target changes at 125 ms gave .439° with motion history vs 1.039° isolated and .437° frozen. | Retain motion history and the frozen control. |
| [Control 04](control04/README.md) | Detected 0, 33 and 67 ms of extra simulated delay. Timing correction lost 40 to 45 at 33 ms. | Keep the estimator diagnostic. |
| [Vision 07](vision07/README.md) | White wrist agreement rose from 4 to 98 of 98 usable simulated sightings. Empty table errors fell from 10 to 0 of 128. | Use the new Auto candidate and check a physical fall. |
| [Control 05](control05/README.md) | Learning the moved cameras won 8/8 in simulation. Goal's motor updates lost to freezing overall. | Try the camera fit in shadow and separate motor updates. |
| [Body 06](body06/README.md) | Multi-pose shape fitting recovered four simulated grip directions within 4.86°. | Test the inferred rotation in closed loop. |
| [Control 06](control06/README.md) | Inferred grip gave 121 vs 21 uncorrected simulated rises, 100 assuming level, 89 with motor updates. | Retain separate geometry and motor comparisons. |
| [Vision 08](vision08/README.md) | Wrist recovery near a stationary ball went from 0 to 117/120 JPEG previews. Empty simulator scenes stayed at 0/254 detections. | Enable bright-region recovery. Check real moving tracks. |
| [Control 07](control07/README.md) | Sandbox demo transport with a simulated drive scored 29 frozen, 31 acknowledged, 36 cold, 27 passive. Faster frozen scored 103. | Separate speed from acceleration in simulation. |
| [Control 08](control08/README.md) | Higher simulated speed alone gave 30 vs 30. Changing acceleration gave 101, losing two loaded drops. Acknowledged motor updates gave 73. | Measure the response to short reversals. |
| [Body 07](body07/README.md) | Reversal response matched on 12/16 simulated probes and abstained on four intermediate cases. | Show the fit and ambiguity in the attended report. |
| [Control 09](control09/README.md) | At 100 raw simulated Goal recorded 57 target-band rises vs 53 at 90 and 37 at 75. Total rises were 93, 92 and 94. | Use the Sandbox ceiling in this project and measure physical response. |
| [Control 10](control10/README.md) | Competitive inverse updates gave 134 simulated rises, frozen 121, full updates 116 and carry 121. | Test within-drop competition on the live clock. Keep motor carry experimental. |
| [Control 11](control11/README.md) | Staggered camera rehearsal gave 79 selective, 76 frozen, 70 CL694 and 42 passive. One drop supplied the entire gain over freezing. | Measure release latency, compare controllers and keep motor updates local to a drop. |
| [Control 12](control12/README.md) | The fixed view reduced median recognition from 200 to 133 ms but lost 17 simulated rises. | Keep stereo onset and compare the alternative during replay only. |
| [Vision 09](vision09/README.md) | Optical estimates matched 333/351 simulated rises with no extras. CL694 scored 91 vs 80 selective and 81 frozen. | Report candidates after hold. Compare with attended observations. |
| [Control 13](control13/README.md) | On the same drops, table steering without extra cues scored 116 selective and 117 frozen. Added centering cost 32 frozen rises. | Replicate under fresh timing and check optical distortion near contact. |
| [Vision 10](vision10/README.md) | Near-face depth correction gave 127 vs 89 plain selective rises. A fixed tolerance gave 138. Adaptive frozen scored 132. | Test fixed tolerance with matched motor controls. |
| [Control 14](control14/README.md) | Fixed range correction scored 119 online, 141 frozen and 51 cold. CL694 scored 70. | Compare selectable modes in practice. Investigate displacement of prior wins. |
| [Vision 11](vision11/README.md) | Dim indoor preview recovery produced 119 paired sightings vs zero. No false positives in 512 simulated empty images. | Use in Auto and test motion and new environments. |
| [Vision 12](vision12/README.md) | After 12 simulated table camera turns PAN kept bouncing on all 12, with 134 rises vs 125 frozen and 56 cold. | Test slower changes, sensor faults and actual camera movement. |
| [Body 08](body08/README.md) | Simulated encoder and drive disturbances gave 102 PAN, 109 learned estimate and 114 previous-position rises. | Replicate the previous-position fallback with matched motor controls. |
| [Body 09](body09/README.md) | On small recorded LeLab moves, both estimates corrected 970 injected spikes with no changes to 485 original readings. Larger movements gave 46 unwanted corrections. | Keep the comparison limited to small motions. |
| [Body 10](body10/README.md) | The fallback improved 109 to 128 simulated rises, but lost to 137 frozen and failed the height replication test. | Keep in simulation. Separate motion and hold evidence. |
| [Control 15](control15/README.md) | Splitting evidence by the preceding action lost 10 rises against pooled and 16 against frozen. | Keep the replay diagnostic. Reject the split selector. |
| [Control 16](control16/README.md) | Reopening PAN checkpoints lost 12 rises against fresh PAN on Windows and gained 7 under Linux. Both lost 10 in mixed physics. | Save continuously in Ready. Keep an independent fresh-start comparison. |
| [Control 17](control17/README.md) | Confidence alone scored 168 vs 150 fresh, 134 full transfer and 160 fit only on new simulations. | Repeat with displaced evidence, frozen and cold controls. |
| [Control 18](control18/README.md) | Confidence tied fresh at 168 and lost to 169 displaced and frozen. Full carry scored 136. | The confidence gain did not replicate. |
| [Control 19](control19/README.md) | Measured-state corrections lost 39 to 52 full carry and 59 send only. | Keep the history comparison in offline replay. |
| [Body 11](body11/README.md) | At 62.5 ms median lead the online full model predicted rises within 21.56 mm mean absolute error vs 20.89 mm from incoming ball motion alone. | Repeat at a later decision time. |
| [Body 12](body12/README.md) | At 35.42 ms median lead, adaptive feedback gave 18.45 mm vs 20.51 frozen across 402 matched rises. The full command test failed. | Learn and report optical outcomes after hold. Keep this estimator independent of motor output. |
| [Vision 13](vision13/README.md) | Gradual camera turns yielded 259 SWEEP rises vs 218 PAN on 24 drops. On 12 paired next drops, disk restore scored 136 vs 163 fresh. | Offer SWEEP as an experiment. It lost under mixed physics in both series. |
| [Control 20](control20/README.md) | Saved memory reduced inverse error on all 11 resumed frozen trajectories. Recall scored 154 vs 149 fresh, falling to 57 vs 77 on switches. | Audit real practice logs. Keep recall experimental. |
| [Body 13](body13/README.md) | On 48 new simulated attempts, remembering lateral returns cut mean error from 11.13 to 10.28 mm. Delayed commands achieved 10.27 mm. | Save and score return predictions after hold. Keep them separate from steering. |
| [Control 21](control21/README.md) | Randomized steering produced about 9 mm of lateral response over 146 matched observations. Threshold steering scored 95 vs 94 fresh and 96 reversed. | Retain the response measurement. Reject threshold steering. |
| [Control 22](control22/README.md) | Continuous steering scored 166 vs 110 reversed, 185 fresh and 202 frozen on 14 new simulated drops. | Keep live commands unchanged. Audit early return forecasts during replay. |
| [Vision 14](vision14/README.md) | With offset camera turns, PIVOT scored 135 vs 111 SWEEP and 118 vs 104. All 36 autosaved attempts reloaded exactly. | Keep PIVOT offline. It missed the recovery criterion and persistence gains depended on the largest win. |
| [Control 23](control23/README.md) | Weighting saved movement by joint goal error scored 58 rises vs 62 fresh, 60 reversed and 52 full carry. | Stop at development. Keep Ready unchanged. |

Each study has a protocol, results, limitations and reproduction command.
The panels overlap. Do not sum their wins or treat repeated simulations as
independent physical evidence. CL694's historical inputs and code stay pinned.

## Next measurements

1. Measure moving-ball visibility and timing in a camera-only drop. The
   stationary tests establish candidate detection only. Paired views can
   agree and still share a physical bias.
2. Run one attended wrist identification. Inspect camera/encoder alignment,
   reference versus achieved response, delivery times and gripper hold.
   Keep logs outside git. Acquire additional directions only as needed by
   the fitted model and actual range of motion.
3. Measure prediction error on a separate physical movement, compare to
   holding the prior and test timing under load. Replay the physical sensor
   clock in simulation. Use the separate practice command to select a
   single trial after identification.
4. Test an attended physical drop under the selected motor and compare
   qualified rebounds, height and off-center misses against a passive hold.
   Separate initial table transfer from learning across exposures.
