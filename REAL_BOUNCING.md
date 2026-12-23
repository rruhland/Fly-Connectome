# SO-101 paddle bouncing on this machine

[Shared learner research handoff](docs/reconstruction/REAL_BOUNCING_TRANSFER.md) ·
[Recorded Reactive 8 attempts and joint traces](artifacts/real_bouncing/desk65/README.md)

The current build lifted and settled in the two recorded trials. Neither
activated the new reload. Sustained active bouncing remains unverified.

## Current experiment

Open **[Bounce-Reactive.cmd](Bounce-Reactive.cmd)** for the current black-face grip.
The window should show **REACTIVE 8**, 100°/s and output 400. The cameras run
directly in the app, so close any other camera preview first. Keep both options
unchecked. This is an attended drop experiment. It starts in Standby.

1. Support the black paddle face level in the chosen return pose, fully visible
   in the table view. Keep the base secured and the path clear.
2. Press **Ready** to hold the pose and load the local motor memory. Remove
   the support, clear the paddle path, then hold the ball over the blue cross
   in both views. Release from still when the ring is green and says **Drop now**.
3. Allow it to return. **Hold** or **Esc** requests hold. Support the arm
   before **Release** switches off torque.

No manual survey is required in this mode. The wrist view rotates left for
this grip. Direct joint control still uses CL694's learned timing. The adapter
uses measured sightings, pauses on lost tracking, and damps accumulated
lift using the encoders. A visible rise and descent adjust the next lift
proposal toward a 16 cm rise. After each return the app waits for fresh paddle
images. **Wrist first · amplified** means the wrist saw a descent one
frame before the table confirmed it. That can increase the first lift to
3° per pitch axis, including on a false release. It does not start a
stroke on wrist motion alone.

Reactive 8 shares the opening across shoulder, elbow and wrist flex. It
filters early travel relative to the size of the acknowledged lift. The
encoders can start recovery while the arm is rising. Visible separation,
slowing and return let the controller load another lift before the next
contact. This is a reactive correction with the same position and speed
limits. First arrival in the display is an estimate from the camera timing
and encoder log. Positive speed means up. A range crossing zero leaves
the direction uncertain. [Desk 64](artifacts/real_bouncing/desk64/README.md)
describes the recording replay, tradeoffs and live test.

For the previous build use
`.\Bounce.cmd --reactive-7 --edge-grip --stroke-speed 100 --arm-output 400`.
Reactive 8 retains the Reactive 7 release and lateral tracking.
It uses the two views to check hand motion and recover a measured return after
brief blur. **Tip right** or **Tip left** identifies the tip in the table view.
The tip must agree with the image. Use **Hold** if it points the wrong way.
**No side cue** means vertical control only. After a visible rise, the app
uses the fall direction and the recent paddle center to measure drift along
one axis. Positive offset means toward the tip. The other depth component
remains unobserved. [Desk 63](artifacts/real_bouncing/desk63/README.md)
has the comparison, remaining misses and instructions for repeating it.

The earlier Reactive 6 profile is still available with
`.\Bounce.cmd --reactive --edge-grip --stroke-speed 100 --arm-output 400`.
It allows a short follow-through on measured descent, softens abrupt
reversals, and limits repeated lowering during a small rebound. It can move
farther during the first 100 ms. Use the same supported level pose and
clearance as before. [Desk 61](artifacts/real_bouncing/desk61/README.md)
compares the nine Reactive 5 attempts with Reactive 6 proposals and describes
the verified sensor recovery. For earlier trials see
[Desk 60](artifacts/real_bouncing/desk60/README.md) and
[Desk 59](artifacts/real_bouncing/desk59/README.md).

## Local drop review

[Desk 62](artifacts/real_bouncing/desk62/README.md) lines up two recorded
attempts with the motor log. One triggered while the ball was still held.
The other lost tracking across the first rebound. Keep the space above
the paddle clear even while positioning the ball.

Recording is off by default. For an attended Reactive 8 session with clips,
launch `.\Bounce-Reactive.cmd --record-drops 2`.
Use ordinary **Ready** with both options unchecked. **REC 2** counts remaining
triggers, including false starts. Use `1` for a single trigger. **REC OFF**
means no more triggers will be recorded in that window. The two views
remain local in `runs/ready/clips` and have the same file stem as the
numeric record under `runs/ready/drops`.

For offline review use `.venv\Scripts\python -m scripts.bouncing.clip_review`
and open `runs/ready/clips/review.html`. This uses the two most recent ZIPs.
Pass explicit ZIP paths to select other attempts. The replay contains the
camera images, so treat it as private along with the recordings. It never
connects to the arm. Use the arrow keys to step by table frame. Compare
the lift estimate or individual joint angles with the acknowledged goals.

## Previous red-face experiments

**[Bounce-Drive.cmd](Bounce-Drive.cmd)** opens the attended 70°/s,
300 output profile with a larger two-camera opening. Press **Ready**
with the paddle level and both options unchecked. The desktop starts
in preview. **Lift amplified** means an upward pitch command increased
on the first step, before travel limits and rounding. **Standard lift**
means the larger step was skipped. Subsequent steps retain the 1.75°
limit. The separate **Lift test** always uses the small 1.75° step.
See [the hardware comparison and simulation replay](artifacts/real_bouncing/desk58/README.md).

After moving the grip, begin a new Ready session to measure the new
blade position, ball scale and response. Keep the red face visible
from the table and allow the wrist camera to see the held ball and
start of the descent. The controller tolerates a tilted wrist view.
It still needs a downward image component and cannot infer an arbitrary
new paddle mount or a fully occluded release. The joint model persists.

For an attended test, launch `.\Bounce.cmd --strong-wrist` from PowerShell
and check for **STRONG WRIST** in the header. Use ordinary **Ready** with
both options unchecked. On a detected drop the [Desk 55](artifacts/real_bouncing/desk55/README.md)
maximum profile can request up to 1.75° of wrist lift on the first
command when the wrist lifts in that direction and early response is
unknown or sluggish. It discounts the extra issued lift on the next
upward request at step two. Speed, output cap and release detection
stay unchanged. A false trigger can move the paddle farther.
The drop log records `strong_wrist` and `summary.opening_wrist_extra_deg`
(extra requested before travel limits and rounding). Check **Measured span**
and **Lift at predicted arrival** for the actual response. Reopen normally
for the original stroke.

To compare speed limits, use `.\Bounce.cmd --strong-wrist --fast-stroke`.
The header should show **70°/s**. This doubles the requested speed for
the up-and-back **Lift test** and live strokes. The automatic Ready
return still uses 35°/s. Acceleration stays at 100 raw, the maximum
accepted by the local LeLab encoder. The output limit remains 150 raw.
At 30 commands per second a 1.75° step repeated in the same direction
advances the target by about 52.5°/s. Increasing the servo speed alone
does not make the target move faster or make release detection earlier.
For a comparison without camera timing, use **Test hold**, clear the
support and hands, then press **Lift test**. Compare the files under
`runs/ready/lifts` at the same pose.

For the higher output comparison use
`.\Bounce.cmd --strong-wrist --fast-stroke --output-300`.
Check **70°/s** and **OUTPUT 300** in the header. **Test hold** uses
the normal Sandbox holding limits. **Lift test** or **Ready** requests
300 raw on the five arm axes at the existing target before the timed
motion. The gripper limit stays at or below 150. LeLab applies the
original device limits if lower. Check **Output cap** after the test
for the applied lift limits. **Hold** keeps the active limits.
Support the arm before **Release**. Reopen without the flags to go
back to the default profile.

[Desk 57](artifacts/real_bouncing/desk57/README.md) adds a check for
fingers moving down with the ball in dim light. If the green ring
clears, hold still and wait for a new **Drop now**. Let go without
lowering your hand. A carried ball can still trigger a stroke.

**Let go from stillness, then move your hand away.** If Ready shows
**Motion above the ball**, the camera saw part of the scene above
the ball moving down with it. Ready keeps holding the paddle. Show
the ball again and wait for a fresh **Drop now**. This check can miss
hand movement or reject a real release if the hand follows the ball.
See [Desk 33](artifacts/real_bouncing/desk33/README.md).

Ready now uses the visible paddle rim to separate the blade from
touching red clutter. No new setup is needed. **Once the ring is green,
let go from a stationary hold.** Lowering the ball while holding it
can start a stroke. [Desk 32](artifacts/real_bouncing/desk32/README.md)
reports the camera, timing and hand-motion tests.

After a drop, **Lift proposals changed** shows how often the online
inverse selected a different shoulder, elbow or wrist flex increment
from the table inverse at the same state. For example, **3/15 (first
+67 ms)** means three of 15 compared exchanges differed by at least
one encoder count, starting 67 ms after activation. These proposals
precede scaling, limits and rounding. Use **Measured span** to see
how far the joints moved. [Desk 31](artifacts/real_bouncing/desk31/README.md)
explains the comparison and the offline feedback delay experiment.

While Ready waits, **Ball too low** means both cameras see the ball
too close to the paddle. Raise it toward the dashed ring. If the ring
moves down because the wrist camera lost the ball, follow it and hold
still. This works with orange and now also with green, white, blue and
violet. Release only at **Drop now**. [Desk 30](artifacts/real_bouncing/desk30/README.md)
reports the two-camera checks and remaining slow-drive limitations.

After each attempt, compare **Lift at predicted arrival** with **Peak**
in the practice window. A small first value and a larger peak suggest
that most of the movement came late. **Timing sensitive** means the
estimate changes by at least 3 mm across the tested camera delay range.
The estimate uses encoders and the initial fall. It cannot confirm
contact. [Desk 29](artifacts/real_bouncing/desk29/README.md) describes
the checks and the stroke strength experiments.

Ready keeps tracking a steady ball across the old nine-second reset.
Release only while **Drop now** is visible. If the prompt clears,
hold the ball over the paddle again until it returns. After a missed
hold, the last untriggered window can be inspected offline with
`python -m scripts.bouncing.dip_audit waiting`. It stores only numeric
observations locally. [Desk 28](artifacts/real_bouncing/desk28/README.md)
describes the timing tests and the fallback that stayed offline.

The [preview guide](artifacts/real_bouncing/desk23/README.md) is optional
and never commands a movement.

Ready now estimates how quickly the pitch joints can lift the paddle.
It learns from ordinary joint feedback and uses the estimate to time
later strokes once it sees a rise. No test move or calibration is
required. [Desk 22](artifacts/real_bouncing/desk22/README.md) reports
50 vs 45 repeats with recovery on 144 rendered attempts. Repeated
physical bounces remain unverified.

After a detected release, Ready now uses the wrist camera to bridge
brief gaps in table tracking. It estimates the height scale from
overlapping observations on each attempt. There is no new setup step.
[Desk 20](artifacts/real_bouncing/desk20/README.md) covers the gain in
second-contact tracking and the remaining misses at 20 FPS.

While waiting for a drop, Ready now times idle joint reads to the
table camera when local frames arrive regularly. It automatically
falls back to the original schedule on irregular feeds. Active joint
writes and return still run at 30 Hz. [Desk 19](artifacts/real_bouncing/desk19/README.md)
reports the timing, repeat and recovery results. The saved summary
includes the age of the latest table frame at release in milliseconds.

Ready uses faster red paddle detection. On 11 saved images the
median table processing time fell from 8.7 to 4.7 ms with identical
marks. Camera FPS, motor cadence and release rules are unchanged.
[Desk 18](artifacts/real_bouncing/desk18/README.md) replays the camera
timing and shows where delayed lift still costs the first hit.

To inspect saved drops offline, run `python -m scripts.bouncing.edge_review`
from the repo root in the project environment. It reads local numeric
tracks without opening cameras or a motor connection. Positive horizontal
motion is to the right in the table image. A visible reversal alone
cannot establish contact. [Desk 16](artifacts/real_bouncing/desk16/README.md)
evaluates edge misses and explains why the live ring stays centered.

The [research index](artifacts/real_bouncing/README.md) separates rendered
closed-loop tests, hardware observations and remaining transfer work. The
browser is a shadow display. The native [Bounce window](Bounce.cmd) and
the optional terminal tools use the Sandbox controller as a library.
Physical bouncing is still unverified. Reconnecting never starts motion.

**Ready now uses [local vertical tracking](artifacts/real_bouncing/desk01/README.md).**
There is no operator camera calibration. The existing LeLab robot profile
and verified servo alignment are still required. The controller starts
with CL694 table motor memory, restores online joint learning and updates
five joint targets at 30 Hz. The gripper holds. The browser shadow uses
a different observation model and can propose different movements.

In a desk pose with known lift direction, Ready now compares the
original table inverse with the online inverse on the same input.
For each of the three lift joints it takes the proposal that favors
upward motion before the normal pitch correction and limits. This
can also reduce a downward step. [Desk 17](artifacts/real_bouncing/desk17/README.md)
details the change. The improvement was strongest on slow simulated
drives. Repeats on rendered camera trials were unchanged. The same
saved motor history loads automatically.

Each Ready session starts with the table stroke and a
[short backswing](artifacts/real_bouncing/desk07/README.md). In a
normal drop pose the three pitch targets can lower past home by up to
0.6° each. Ready measures the difference between held targets and
encoders while waiting. If a joint has already settled lower under
load, it can shorten that joint's backswing for this drop. The full
upward travel remains available. After a drop the
controller measures how far the three lift joints moved in about 100 ms.
If they responded quickly, it reduces their combined tilt on the next
drop to leave time for another hit. The [response estimate](artifacts/real_bouncing/desk06/README.md)
resets at Ready while the learned motor model remains saved. This also
applies to fresh comparisons, which restart the motor model each drop.

### Repeated drops on Windows

1. Close any old practice window after supporting and releasing the arm.
   Disconnect LeLab manual preview, stop browser capture, connect the
   clamped arm and cameras and open **Bounce.cmd**. Leave both options
   unchecked. The desk selects exposure before opening the motor port.
2. Support the paddle level in your drop pose with the whole red face
   visible in the table view and the blue cross near its center. Clear
   the path and press **Ready**. It energizes at the measured pose.
   Remove the support once the arm holds.
3. At **Show ball**, hold one 40 mm ball over the paddle center
   near the dashed blue ring in the table preview. Keep the ball visible
   in both cameras. If the ring moves lower during **Show ball**,
   bring the ball to the new position and hold still. Once the ring
   is green, avoid lowering the ball by hand. The cameras can confuse
   a downward hand movement with a drop, especially a quick one.
   If the ring is missing, about 20 cm above center is
   a starting point. The ring turns green when the controller recognizes
   a steady hold. It is only a suggestion. Allow about 0.3 seconds
   for a steady reading. Wait for **Drop now**, then let go cleanly.
   If the image above the ball appears to move with it, Ready checks
   the next table frame for separation and looks for a fresh wrist view.
   If it goes back to **Show ball**, pause again. The controller estimates local
   height relative to the visible blade and reacquires the blade on
   return. No held reference heights or hand-guided sweeps are needed.
   The requested profile remains acceleration 100 raw, speed 35°/s,
   Sandbox starter output and ±8° local travel within the joint limits.
   If a lift joint has less than 1.75° of travel left, the window names
   the most constrained joint. This is an advisory. No extra setup step
   or calibration is required.
4. After loss of the ball, six seconds of play, or **Return**, wait for
   **Drop now** again. A separate return controller steps toward the same
   target by up to 0.8° per exchange and checks five consecutive encoder
   readings within 1.5° on all five axes. Missed releases leave it waiting.
   No return motion trains the learner. **Hold** or **Esc** cancels repeated
   play. A failed exchange or stale camera feed also ends the loop.
   Ready after Hold uses the same session target. To set another drop
   position, support the arm, choose **Release**, reposition and press
   Ready. Closing the window requests hold and disconnects without
   disabling torque. A disconnected bus cannot confirm a hold.

### Optional one-shot measurement

For a motor test without a ball, support the arm in the drop pose with
the full blade in view and press **Test hold**. This holds the current
pose. Remove support and clear the path. **Lift test** on a held arm
requests up to 1.75° of shoulder lift, elbow flex and wrist flex
together, then returns to the original targets. A joint near its limit
uses only the remaining travel. The base, roll and
gripper targets stay unchanged. The regular stream and limits apply.
Esc requests hold at the measured pose. Support before **Release**.

The test writes joint exchanges, raw load readings when time permits,
and numeric table-camera blade centers to `runs/ready/lifts`. It does
not train the bounce motor. No lift test is needed before **Ready**.

### Reading the last stroke

In the shoulder, elbow and wrist response line, **flat 301 ms** means
the feedback spanned less than 0.25° for the whole active trace
while the target stayed at least 1.75° from its starting value in one
direction for 301 ms. This appears only after at least 150 ms of
continuous readings. A dash means no confirmed response time or flat
interval. Loading, clearance and feedback problems can look similar.
This readout never stops or starts a movement. See the
[offline checks](artifacts/real_bouncing/desk24/README.md).

The saved motor update count measures completed regression pairs.
To check how often the learner actually changed a proposed movement,
run this offline on local PAN logs from the project root.

```powershell
python -m scripts.bouncing.influence (Get-ChildItem runs/ready/drops/*.json).FullName
```

Each line compares the logged learner against the frozen table fit
(`versus_table`), the fit at the start of that drop (`versus_start`),
and a fresh table fit learning during the drop (`versus_fresh`).
`count` reports active exchanges with at least one
encoder count of proposal difference. `first_ms` starts at controller
activation and `peak_deg` is the largest absolute per-axis difference.
The replay keeps the observations and acknowledgements fixed. It cannot
predict a physical bounce for the alternatives. See
[Desk 11](artifacts/real_bouncing/desk11/README.md).

After the cameras see the ball rise, Ready advances the table player's
arrival estimate for later strokes by up to 133 ms in a known lift pose.
It simulates a small lift in the response model and uses the estimated
time to peak upward speed. The previous 67 ms lead remains the fallback
for an unresolved response. The estimate resets on each Ready press.
New logs include the initial response weights as penalties under
`response_window` so replay can reconstruct the timing. The first drop uses the saved motor
fit with its accumulated confidence. After a responsive stroke, Ready
keeps the fit and checks its predictions against the original table
learner on the new drop before trusting them again. A slow response
keeps the accumulated confidence. The saved log records these modes as
`follow1` and `carry1`, respectively. Both keep learning.

In a known lift pose, Ready uses the held ball and the first fall to
estimate when the ball would reach the original paddle plane. If that
estimate is between 0 and 200 ms ahead at activation, a short recovery
starts 85 ms after activation. For 100 ms the controller pulls each
raised pitch target 85% toward the starting reference. This can reverse
a lift increment, including on the first drop. The existing step,
backswing, speed and position limits still apply. If the estimate is
missing or already elapsed, Ready skips this adjustment. The log records
the scheduled start in `summary.unload_ms` or null. This is a timing
decision, not a contact measurement. See [Desk 35](artifacts/real_bouncing/desk35/README.md).

After a visible rise, Ready also estimates how much each lift joint
contributes to upward speed. It assigns a larger share of the face
tilt correction to joints expected to contribute less. This requires
measured pitch response from a previous drop in the session.
The current `pitch_allocation` profile is `ascent1`. Older `reuse1`
logs use the table player's rise cue alone. Older `rebound1`
logs retain both timed recoveries without lift reuse. Older `unload1`
logs retain only the first recovery and `leverage1` retains the original
split rule without timed recovery.
The summary's `pitch_shares` gives the average requested fractions for
shoulder, elbow and wrist before clipping, or null when unused.
[Desk 34](artifacts/real_bouncing/desk34/README.md) reports simulation
results. Physical repeats remain unverified.

On later descents, Ready can recover lift travel again. It requires a
visible rise and a measured upward paddle speed above 100 mm/s during
this drop, estimated from pitch encoders over two consecutive intervals.
It can pull raised pitch targets toward the starting pose for 90 ms
around the predicted return, up to 85% per exchange at 180 mm/s.
This can reverse an increment. The log lists eligible exchange times
in `summary.rebound_ms` relative to activation. They do not establish
actual contact. See [Desk 37](artifacts/real_bouncing/desk37/README.md).

After the ball rises, a slow arm can get a second lift request based on
the strongest upward step accepted for each pitch joint in this drop's
opening. This can reverse a lowering command. It requires a weak or
initial response estimate and fades out at 120 mm/s. No step is carried
into another drop. `summary.lift_reuse_ms` lists the affected exchanges
before final limits, in milliseconds since activation. See
[Desk 38](artifacts/real_bouncing/desk38/README.md) for offline results.

During this second lift window, Ready also checks for a rising ball in
either camera before the table player has recognized a rise. A cue
lasts up to 150 ms within the original 185–440 ms window. It cannot
start a drop. `summary.ascent_ms` lists the subset of lift reuse times
that depended on this extra cue. A requested lift does not confirm
contact or actual joint motion. [Desk 41](artifacts/real_bouncing/desk41/README.md)
includes slow-wrist and low-rebound tests.

Desk Ready now measures the first learned increment from the table motor's
own starting reference. This keeps a loaded joint's initial sag from being
issued as part of the stroke. Actual encoder angles and confirmed targets
still drive learning. New desk records include `stroke` so older drops can
retain their original behavior on replay. See the
[initial movement tests](artifacts/real_bouncing/desk10/README.md).

After a desk drop, the window compares target changes and measured
joint spans for shoulder, elbow and wrist flex in that order. Target
change is the largest absolute change from the initial goal. Span is
the encoder range during the active exchange, including the final
readback if available. A large target with little span means that the
issued motion did not show up in that window.

**Output cap** shows the range of raw Sandbox limits applied across the
three pitch joints during active writes. This measures neither torque nor
speed. New lift and practice logs include the requested limits and
available connection diagnostics under `drive`, plus `output_caps_raw`
on individual writes. Older records lack this information.

Response measures time from the sample preceding a 0.25° target change
to the first of two readings at least 0.25° in that direction. A dash
means there was insufficient evidence, including short recordings and
reversals. The time includes communications and sampling. Lift and
peak upward speed come from joint readings and the learned paddle model.
Speed averages over two intervals. Neither value proves ball contact.
When a first crossing can be estimated, **At arrival** shows the signed
speed near that time. Positive means rising. The range in parentheses
varies the assumed camera delay by ±15 ms with a blade fit or ±30 ms
with frame timing alone. A range straddling zero means that even
the direction is sensitive to timing.
The line below shows the estimated contribution of each pitch joint
during that same peak interval. A negative number means that joint
opposed the lift. The total includes base and roll, so the three displayed
values can differ from it. See [Desk 08](artifacts/real_bouncing/desk08/README.md).
The numeric report is saved under `summary.motion` after hold. It does
not change the commands or trigger stops.

The trigger frame readout shows the last estimated ball height above
the starting paddle and the time since the frame reached the host.
**Table cue** or **Paired cue** identifies a descent confirmed by the
table alone or both cameras. **Separation** indicates that a second
frame resolved ambiguous hand motion. **Blur cue** means the lower
edge of the ball moved and spread while texture above it stayed put
or moved up. These labels describe the release decision.
Host age excludes shutter and USB delays. The separate `summary.approach`
estimates use the last two heights or the fall from the held height
to project arrival in milliseconds from activation. They can be late
by a full frame or more. They are diagnostics only.

After a drop, **Image lag** estimates how far the table image trails
measured paddle motion. Ready compares the moving red face to the
height inferred from the encoders. It needs a visible change of direction.
If the motion is too small or the timing is ambiguous, the usual
observation duration stays on screen. No calibration movement is needed.
This estimate includes camera exposure and transport relative to joint
readback. It is separate from the displayed host age.

The [alignment report](artifacts/real_bouncing/desk27/README.md) is
saved in `summary.motion.image_sync`. When both estimates exist,
`summary.approach.aligned_fall_ms` subtracts that delay from `fall_ms`.
This retrospectively estimates time from activation until the ball
would reach the starting paddle plane. A negative value suggests a late
trigger. This estimate cannot establish contact or change motor timing.

The camera line shows the latest **estimated arcs** in centimeters.
The desk looks for a descent, a reversal near the initial paddle plane,
an upward flight and a visible apex. A missing arc means the video
could not establish that sequence. A hand, a moving camera or a bounce
on another surface can also cause an apparent reversal. These estimates
are saved as `desk_arcs`, separate from the stereo contact analysis.
They do not select any motor command in Ready.

### Camera and setup assumptions

For the lowest processing delay, start Bounce with the separate browser
monitor server stopped. Ready then takes frames directly from the configured
cameras. With a monitor server running it automatically shares that server's
JPEG stream. Both paths keep the same exposure selection and camera settings.

The table caption shows milliseconds from camera read completion to the
tracked, aligned observation. This excludes exposure, USB buffering and the
subsequent wait for a motor cycle. Each saved desk drop with timing samples
includes `table_processing` rows of capture time, processed time and a direct
camera flag, plus `summary.table_processing_ms_p50_p95`. The default desk
learner checks both camera buffers again after every encoder read. It
uses only observations completed by the feedback timestamp.
`summary.table_during_read` counts table frames completed during encoder
reads and used by control. A wrist observation can confirm the start
of a fall up to 50 ms after the table frame if it is already available.
The table view must show descent against a stable blade. When both
views lose the falling ball, a drop can still be missed. See the
[release tests and archived misses](artifacts/real_bouncing/desk13/README.md).

With direct camera input, Ready can recognize early motion from the
color streak below a held ball. It tries this on the first drop and
while early joint response remains weak. A short jump to a much lower
object can also be ignored when its size changes or wrist confirmation
is missing. These tests use the ordinary drop pose and add no setup
steps. Lowering the ball by hand can still start a stroke. The local
log stores numeric comparisons in `onset.edge1` and timestamps under
`onset.ignored_jumps`. See [Desk 39](artifacts/real_bouncing/desk39/README.md).

The table tracker briefly searches near a recently seen ball for a
washed-out streak if the regular detector misses it or jumps elsewhere.
For 115 ms after a regular detection, a jump to a much smaller, distant
orange patch leaves the local search in place. The [drop guide](artifacts/real_bouncing/desk15/README.md)
uses the held blade size and recent table frame intervals. It aims for
about 23 cm at 20 FPS or 20 cm at 30 FPS, leaving room at the top of
the table image. A shifted camera or grip can change the apparent height.
After a steady table track for at least 240 ms without a paired wrist
mark, Ready can suggest a position about 5.5 cm lower. This happens at
most once per waiting window, before a wrist sighting or lock. The saved
drop log includes `summary.guide_change` if the suggestion changed.
The ring is drawn after tracking, disappears during play and never
triggers movement.

Once released, the learner allows for exposure blur by projecting recent
descending positions an extra 45% of the observed frame interval, within
the original 90 ms limit. The recorded mark, time and release decision
use the measured position. New `pause2` logs replay this timing.
[Rendered tests](artifacts/real_bouncing/desk14/README.md) improved
repeat counts but still missed releases. This timing estimate has not
been validated during a physical bounce.

If the table clock can no longer supply a position, Ready can use
a wrist mark less than 68 ms old paired with a visible blade. It
expires when the last valid table position reaches 175 ms of age.
The fallback cannot start a stroke. The log records which wrist
timestamps were used in `wrist_relay.uses`, plus
`summary.wrist_fallback_reads` and `summary.wrist_scale_pairs`.
The measured table history stays separate from these estimates.

Orange has the most physical camera evidence. Ready can also
[look for white, bright green, blue or violet](artifacts/real_bouncing/desk26/README.md)
during the same hold. These colors have only been tested in simulation.
You can switch balls between attempts without changing a setting.
The preview says **Auto** during search and shows the estimated color
when selected. Wait for **Drop now**. The other colors need both views
to see the hold and the start of the fall. Glare, similar objects and
an obscured wrist view can prevent detection. The automatic lower ring
suggestion still uses orange observations. Logs store the selected
measurements for replay and report alternate colors in `summary.ball_color`.

The default uses the configured table and wrist views. It assumes an
upright side view of the drop, an approximately 152 mm blade, a level
start and enough contrast to see the ball and the red blade. It estimates
height only. It cannot reconstruct lateral depth, certify rebounds or
compensate for arbitrary camera roll.

The [table view](artifacts/real_bouncing/desk05/README.md) uses
stationary background details to compensate for modest shifts and tilt.
Ready also [estimates perspective and brightness changes](artifacts/real_bouncing/desk25/README.md)
from the upper part of the image. Keep some fixed detail visible there.
The drop ring follows the current view. No lens calibration is required.
Depending on the fit, numeric table transforms are 2×3 or 3×3 matrices.
The preview shows the original view. If the scene changes too far to
match, Ready discards the old release cue, returns after an active
stroke and looks for the paddle again. Keep the ball and paddle visible.
An almost blank wall, strong parallax or a large change of viewpoint
can still interrupt tracking. No new reference heights are needed.
The local record contains joint and optical evidence for replay. No
stereo rise scores or return predictors are fitted from these estimates.

The window tries short exposure, then switches to automatic exposure
if either preview is dim or slow. The old local flag files are ignored.
With automatic exposure we measured about 20 distinct frames/s per camera.
With fast exposure and a phone light we received 1,713 table and 1,701
wrist frames in about 57 seconds (30.08 and 29.74 fps). In dim light the
fast wrist stream sometimes slowed to about 1 fps.

### Prior attended stereo tests

These used a saved contact registration and a different tracker
(`streak1`). The 15 cm check reconstructed roughly 12–13 cm.

**Hardware result.** The first two fast trials restored motor memory
from 2,330 to 2,605 to 2,635 updates. Both ended on optical loss.
The first requested a 7.03° elbow span with no measurable elbow span
during active exchanges. Wrist flex moved 2.02°. The second return
missed the drop-pose tolerance. No complete optical rise was confirmed.
The effect of output limit, load and actuator delay remains unresolved.
These results do not establish a benefit from learning over a fresh start.

For the older [SWEEP](artifacts/real_bouncing/vision13/README.md)
experiment only, select **Use saved stereo survey and follow camera turns**.
It requires a matching `runs/ready/survey.json`. **Survey • optional**
replaces that file with a 20-second two-view survey. The default Ready
path neither reads nor overwrites that file.

**Learning across attempts.** During play the control loop copies completed
motor fits about every quarter second when there is new evidence. A worker
flushes and atomically replaces `runs/ready/<profile-and-prior>/learner.npz`.
The final save waits for pending writes on each played attempt. Only measured
intervals following acknowledged targets count. The statistics include
the regression matrices, competitive evidence and sample counts. Pending
actions, optical history, arming and the drop pose never reload from disk.
Numeric logs in `runs/ready/drops` include the starting memory for offline
replay. Keep this local directory when updating the checkout.

On Ready the motor memory line reports the number of updates restored
for this arm and table prior. **Saved locally** counts only completed disk
writes. The live count can lead it during play. A forced exit can lose
changes since the last completed write. An interrupted replacement leaves
the preceding checkpoint usable. Each count represents a measured joint
and time horizon, so a single motor exchange can add many updates.

**Compare fresh starts** trains each drop from the original table prior and
saves separately under `comparison` alongside the main checkpoint. Clear
the checkbox to resume the main learner. [Control 16](artifacts/real_bouncing/control16/README.md)
found both gains and regressions from carrying state. A growing update
count measures experience. Score performance separately.

**Recent camera rises** shows up to five completed drops, oldest first.
Zero means the cameras detected no complete rise. A question mark means
the estimate was unavailable. Ready reloads the history for this arm and
prior. Main practice uses `progress.json` beside the checkpoint and fresh
starts use `comparison/progress.json`. Both files record starting and
final update counts and the number of rises in the target band. The motor
never reads these summaries. [Vision 14](artifacts/real_bouncing/vision14/README.md)
checks continuous checkpointing during simulated camera motion.

**Last-drop readout.** After hold, the window estimates how many times
the cameras saw the ball rise from the paddle, the median height and
how many estimates fell in the 12–20 cm target band. Missed views or a
hand over the blade can distort the count. The next line compares the
average prediction error for the updating [rise estimator](artifacts/real_bouncing/body12/README.md)
and its original simulation fit. Smaller errors mean closer agreement
with the cameras. Both estimates use only the part of the log available
before expected contact. The height estimator learns after the entire drop.

**Return position error** compares the [lateral predictor](artifacts/real_bouncing/body13/README.md)
with its original simulation fit. It estimates where the ball will come
back relative to the moving paddle, measured horizontally when the ball
descends to about 5 cm above the face. The error is the average distance
from those predictions to the camera observations. A low error can
include a correctly predicted miss. The predictor replays exchanges in
order during hold and learns as each later descent becomes visible.

The independent rise history is saved beside the motor checkpoint as
`impact.json`. It includes the latest pre-contact forecasts and observed
heights. Fresh comparisons write independent estimates under
`comparison/impact`. Lateral forecasts, observations and learning are
stored in `return.json` or separately under `comparison/return`.
These observations never change joint commands.
Numeric practice logs now include the optical estimates used in the
readout. Use `python -m scripts.bouncing.practice --replay PATH` for a
separate reconstruction from the recorded measurements.

When a paddle outline is available, new Ready logs also save its squared
ellipse axes in `table_outlines`, paired with the table mark by timestamp.
This adds numeric data only. For an offline check of the falling line,
projected tilt and sideways rebound, use
`python -m scripts.bouncing.plumb_audit --practice PATH`.
Missing observations give null estimates. [Desk 44](artifacts/real_bouncing/desk44/README.md)
tests next-drop adjustments in simulation. Ready does not apply them.
The [Desk 45](artifacts/real_bouncing/desk45/README.md) post-drop
report in `summary.optical_response` estimates how measured pitch and
roll rotate the visible paddle. It also estimates ball speed across
the falling line when a clear rebound is visible. With no descent,
`reference` is `image` and only image-relative motion can be estimated.
These optional diagnostics run after hold and require no setup movements.

On native desk camera runs, [Desk 46](artifacts/real_bouncing/desk46/README.md)
compares Ready's release time with a second rule that checks motion blur
and whether the fingers followed the ball. It runs after the hold request
or when an idle wait ends. Look for `onset.profile_comparison` in a drop
or `profile_comparison` in `waiting/latest.json`. Positive `early_ms`
means the second rule fired on an earlier camera frame. A null candidate
means it had no cue by the end of the saved interval. The comparison
is omitted without usable views or if replay disagrees with Ready.
No video is saved. The comparison has no control over the arm.

[Desk 52](artifacts/real_bouncing/desk52/README.md) adds an optional
`direction` entry to that comparison. A stable, pre-drop outline
estimates how much a vertical line would lean in the image if the
paddle were level. Positive `slope` means toward the right as the
line goes up. The `edge` and `guarded` entries give the first camera
timestamps that would have triggered in this orientation, or null
for no trigger in the replay window. The marks come from the actual
attempt. The replay cannot tell where the ball would have landed
if the operator had aimed elsewhere. Ready's ring and motion are unchanged.

[Desk 53](artifacts/real_bouncing/desk53/README.md) checks whether
nearby fingers appear to travel with the ball. When the aligned
guarded replay finds a cue, `direction.coupling` contains a second
candidate timestamp and any vetoes. A null candidate means this
second rule found no release before the replay ended. The ball
and support displacements are in apparent ball radii. A null
support value means there was no local displacement estimate.
This diagnostic runs after hold and cannot certify hand clearance.

[Desk 54](artifacts/real_bouncing/desk54/README.md) tests how soon
the learner can adjust its stroke using completed joint exchanges.
Only two archived attempts supplied a usable measurement, at 133
and 166 ms. Both matched Ready's initial assumption of slow travel.
Ready retains the table inverse across sessions and starts fresh
on the pitch estimate at each new Ready pose. The experimental
mid-stroke correction is available in offline evaluation only.

[Desk 55](artifacts/real_bouncing/desk55/README.md) measures how
much the first wrist command can change the opening lift. A 15-count
target matched the first 33 ms of movement after command delay for
all 184 candidate wrist models compared with the larger 20-count
target. The result comes from one recorded sustained movement and
simulated responses. The new projection runs only in offline tests.

[Desk 47](artifacts/real_bouncing/desk47/README.md) checks for a
more complete paddle rim when the largest red region fits poorly.
This runs automatically in the table view. A second red object can
still distract it. If the cross is on the wrong object, keep the
ball out of view until the cross is back on the blade. Lowering a
held ball quickly can trigger a stroke.

[Desk 48](artifacts/real_bouncing/desk48/README.md) adds a post-hold
estimate in `summary.roll_comparison`. When measured joints, visible
paddle outlines and a rebound provide enough information, it reports
the first available decision time after release detection, apparent
sideways speed and a hypothetical wrist-roll target relative to home.
A null value indicates insufficient evidence. This estimate never
commands the arm or changes the learner.

[Desk 50](artifacts/real_bouncing/desk50/README.md) adds a second
post-hold comparison under `profile_comparison.boundary`. It looks
for the lower edge of the ball moving and widening in both cameras,
and checks whether nearby fingers moved with the ball. Positive
`early_ms` means this rule saw a cue before Ready. A null `candidate`
means it found none in the available frames. The `blocked` count
records apparent hand movements rejected during replay. These are
diagnostic estimates only. They cannot confirm a release or start motion.

### Single-drop practice

Use the project root. The four demo commands use simulated cameras and
the Sandbox test bus. The last checks both real camera feeds, with no
serial access. The [Control 11 results](artifacts/real_bouncing/control11/README.md)
show where this setup missed or reacted late. Physical play is unverified.

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONPATH = (Resolve-Path src).Path
$python = "..\SO-101-Sandbox\.venv\Scripts\python.exe"
.\.venv\Scripts\python -m scripts.bouncing.practice --demo
.\.venv\Scripts\python -m scripts.bouncing.practice --demo-range
.\.venv\Scripts\python -m scripts.bouncing.practice --demo-pan
.\.venv\Scripts\python -m scripts.bouncing.practice --demo-sweep
.\.venv\Scripts\python -m scripts.bouncing.practice --demo-feedback
& $python -m scripts.bouncing.practice
```

The feedback demo adds simulated encoder spikes and a weak drive.
It records raw measurements and flags any estimates used to steer.
[Held tests](artifacts/real_bouncing/body10/README.md) showed a gain
in bounce count and a loss in height consistency on one panel.
This option stays in simulation.

For the first physical test, check a camera-only fall and measure a wrist
reversal as described below. In the monitor use **Auto** with normal
exposure. The camera check prints recent ball and blade detections,
aligned pairs and consecutive pairs. High FPS alone cannot establish
usable tracking. An old monitor reporting `vision08` lacks the
[dim-scene recovery](artifacts/real_bouncing/vision11/README.md).
Keep both cameras running. Disconnect LeLab's manual preview
and unlink telemetry so the local Sandbox controller can own the bus.
An attended session starts with `& $python -m scripts.bouncing.practice --attended`.

1. **READ** opens the configured port. With the arm supported and torque
   off, type **SURVEY**. Move the blade by hand for 20 seconds through
   different positions and orientations. Show the 40 mm ball in varied
   positions in both cameras. Repeat **SURVEY** to add observations.
   **FIT** checks withheld poses, fits both views and estimates grip roll.
   This session uses its own encoders and does not import a dashboard fit.
2. Secure the base, support the arm with the paddle level, and clear the
   path around it. Keep the cutoff accessible. Type **HOLD** to request a
   hold at the current pose. Have the ball ready over the blade.
3. **PASSIVE** records one held-paddle trial. **DROP** selects online
   Goal with a fresh competitive inverse. **FROZEN** keeps the table
   inverse. **CL694** selects the original controller. Each selection
   starts one window. Wait for the ready message and drop from about
   20–25 cm above the center. Keep hands out of the stroke path. A
   lowering hand or bad detection can also look like a release.
   **RANGE** uses [corrected stereo](artifacts/real_bouncing/vision10/README.md),
   table steering and online updates from issued commands. Compare it
   with **RANGE-FROZEN** and **RANGE-COLD**. The former led the
   [latest simulation](artifacts/real_bouncing/control14/README.md).
   **RANGE-COLD** discards the acquired joint inverse for that trial.
   Range corrections affect policy input. Post-hold review still uses
   the original triangulated points. Replay checks the corrections by
   rebuilding the controller inputs from the recorded marks.
   **PAN** adds [table camera turn recovery](artifacts/real_bouncing/vision12/README.md)
   using the blade center and measured joints. **PAN-FROZEN** and
   **PAN-COLD** repeat the same visual adaptation with different
   joint learning. The wrist camera must stay in its original mount.
   PAN can reacquire a rotated table view on a later attempt from the
   original survey. Translation, roll and zoom can require another survey.
4. The controller waits up to 10 seconds for two descending paired
   observations. It can then drive five joints for up to six seconds
   at 35°/s, acceleration 100 raw, with targets within 8° of each
   starting reference. This bounds requested targets only. It keeps
   the gripper target. Ctrl+C requests a hold. A feed interruption,
   expiry or failed exchange ends the attempt. No automatic restart.
5. Keep supporting the arm before typing **RELEASE SUPPORTED** to release
   and leave. A dropped connection cannot guarantee a hold. For a new
   mount or a camera move outside PAN's scope, start a new survey. Numeric logs remain in
   `runs/practice`. Use `& $python -m scripts.bouncing.practice --replay <file>`
   for an offline check of requests and encoder rounding. Version 2 also
   saves the paired marks and fitted lenses locally. Replay reconstructs
   3D points, then reports the [fixed-view alternative](artifacts/real_bouncing/control12/README.md)
   as `fixed_lead_ms`. Positive values indicate earlier recognition. Null
   means no comparison. It does not change the active trigger. Uncommitted
   captures belong to a final exchange without a recorded command.
   A final encoder reading may complete an earlier movement. Replay checks
   that reading separately from acknowledged commands.
   No saved log can trigger physical playback.
   For an online DROP, RANGE or PAN log, use
   `& $python -m scripts.bouncing.motor_report <file>` to verify the log
   and compare the updated inverse's command prediction with table memory
   [after movement and after holding](artifacts/real_bouncing/control15/README.md).
   Better prediction alone does not establish more bounces.
   For a PAN or SWEEP practice log, run
   `& $python -m scripts.bouncing.recall_report <file>` to check
   [how much saved motor experience helps](artifacts/real_bouncing/control20/README.md)
   explain the measured joint movements. The report verifies replay,
   checks every saved statistic against an independent reconstruction,
   and prints errors in encoder counts for fresh, saved and blended fits.
   Each uses the same actual commands. Smaller errors mean a closer fit.
   The first drop starts with no saved experience, so all three agree.
   To check [earlier return predictions](artifacts/real_bouncing/control22/README.md)
   on the same PAN or SWEEP log, use
   `& $python -m scripts.bouncing.steering_report <file>`.
   It replays the original controller with zero added steering, verifies
   the recorded commands and reports distances to visible returns in mm.
   The opposite count flags a prediction on the wrong side of center
   along the actual offset. Each file starts with the simulation fit.

After hold, practice prints [optical estimates](artifacts/real_bouncing/vision09/README.md).
Version 2 replay also computes them. Each candidate lists the time from
window start, observed rise above the moving paddle, radial distance from
center and signed error relative to the expected contact plane. Positive
plane error means above the face. Missing the apex can hide a bounce.
A hand or another object at the face can look like contact. Compare
these estimates with what you saw and against **PASSIVE**.

### Monitor port

The default is [8790](http://127.0.0.1:8790/). If an older server is still
running on 8788 or 8789, stop its camera streams in the browser. To use
the updated monitor run these commands from the project root.
Use the same PowerShell session or set the same variable for the identification
and comparison commands below. Only one monitor should be capturing at a time.

```powershell
$env:BOUNCE_MONITOR_PORT = "8790"
.\Start-Bouncing.ps1
```

### Camera-only drop

Open the [running monitor](http://127.0.0.1:8790/) and leave the motors disconnected.
Keep the cameras still. With **Auto** and normal exposure, check that green
markers follow the same ball. Drop it vertically onto a level, supported
paddle visible to both cameras. Use **Save 10 s of tracks** promptly after
the rebounds. This needs no ruler or telemetry. It saves host timestamps,
ball and red-blade candidates and optical estimates locally, without images.
The 0/5/10 cm procedure below is still available for the reference model.
Run `python -m scripts.bouncing.track_score` in the project environment to
replay the newest saved window. Pass a JSON path to select a different one.
Each pair of error numbers gives the median and 90th percentile.
The clock comparison reports mean pixel error for host receipt, a fitted
frame interval and a selector using prior pixel errors. These figures share
the same samples. The live clock still uses host receipt time.
The analysis measures next-position error before updating, pairs inferred
reversals within 60 ms, and compares estimated heights within 30 ms after
correcting for acquisition skew. A missing estimate produces null. Matched
reversals do not establish contact with the paddle.

Auto includes [oblique and shaded ball detection](artifacts/real_bouncing/vision07/README.md)
and [bright region recovery](artifacts/real_bouncing/vision08/README.md).
Newly launched monitors tag Auto tracks with `vision08`. To compare both
detectors on 120 JPEG previews per camera while the monitor is running,
use `python -m scripts.bouncing.compare_live --rescue`. Leave Auto and normal exposure
selected during the check. It saves no images and requests no motor access.

### Learn the views from joint feedback

Use this separate shadow experiment once LeLab has fresh calibrated joint
readings. The browser never requests motor movement. Select a live trace,
enable Shadow, link LeLab telemetry, and choose **Start survey**. This
clears any active height reference and proposal history in memory. The
previously saved height reference stays on disk.

1. With the arm supported and free to move, show the red blade at several
   different horizontal, vertical and depth positions. The tabletop view
   provides the blade marks. Rotation at a single point is insufficient.
2. Show the 40 mm ball at varied positions in both views. Move slowly so
   the asynchronous cameras can be paired. The two stages can overlap.
3. **Fit views** becomes available at 16 distinct blade poses and 16
   ball pairs. An underconstrained fit needs more independent movement.
   The monitor withholds every fifth observation to check projected blade
   error and disagreement between monocular ball estimates. The reported
   medians measure consistency. They do not establish absolute accuracy.
4. Check the proposed X, Y and height near the blade. A fitted rig feeds
   full 3D observations to both shadows. It retains the starting encounter
   origin through the flight. Camera mode changes or repeated large blade
   errors invalidate the survey. Restart after moving a camera or the grip.
   **Clear survey** or unlink to discard the fit.

[Control 05](artifacts/real_bouncing/control05/README.md) tested the
estimator on simulated probes. Live fitting uses host timestamps and the
table arm prior. The survey also collects unclipped red blade outlines
to estimate the grip angle using [Body 06](artifacts/real_bouncing/body06/README.md).
Vary the face orientation as well as the center to make the angle observable.
After fitting, check the grip message. An identifiable estimate above 10°
with median relative fit residual at most 0.10 changes the Goal shadow's
assumed normal and derivative. The CL694 comparison retains the table
mount. An inconclusive fit leaves both on the original geometry.
This is a model adjustment only. Never add the angle to a joint target.

[Control 06](artifacts/real_bouncing/control06/README.md) includes a
separate frozen motor control, which won in aggregate over online updates.
Live Goal keeps its within-drop updates. Version 3 shadow logs record the
assumed roll for reproducibility and still contain no physical actions.
This remains an experimental shadow input and cannot authorize a strike.
The grip estimate requires a server launched with the outline code. Check
for a grip message after a fit. Earlier servers have the camera survey only.

### First attended motion measurement

**The project now requests 100 raw acceleration**, the highest accepted
by both the local Sandbox follower and its motion packet encoder.
The physical identification probe still requests 10°/s, with the same
output limits and gripper target. The demo and the [simulated profile
study](artifacts/real_bouncing/control09/README.md) use 35°/s. The
separate LeLab step adapter requests 100 at the selected LeLab speed.
No shared LeLab defaults or persistent motor configuration are edited.
The number is a command setting. Actual acceleration depends on the
drive, the motion and the load.

Run from the checkout root. The sibling Sandbox Python environment has the
native servo dependencies. These first commands use no physical serial port.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path
$env:MUJOCO_GL = "glfw"
$python = "..\SO-101-Sandbox\.venv\Scripts\python.exe"
& $python -m scripts.bouncing.identify
& $python -m scripts.bouncing.identify --demo
```

The first command checks the saved joint alignment and camera stream.
The second exercises one fake wrist experiment. For an attended test,
leave the browser cameras running, unlink telemetry and disconnect the
LeLab manual preview from the motor port. Only one process can own the
Sandbox bus. Use the same terminal and run
`& $python -m scripts.bouncing.identify --attended`.

1. Confirm the displayed follower port. **READ** opens that device once.
   Check the displayed joint angles. Enter anything else to leave.
2. With the base secured, arm supported, workspace clear and cutoff in reach,
   **HOLD** requests all six joints to hold their current positions.
3. Enter **wrist_flex** to measure one 2.4 s session. Its direct reference
   increments are bounded to ±2.3° around the starting reference of the chosen
   joint. That is a reference envelope. Physical sag or overshoot can exceed
   it. No other joint receives a changing target during the experiment.
   Ctrl+C requests a hold. The tool also requests a hold on completion or
   a failed exchange. A disconnected bus cannot confirm a hold.
4. The terminal prints the file under `runs/identification`, exchange time,
   measured ranges and a fit on the first 70% of paired samples evaluated
   on the rest. Single-axis measurements generally do not identify a full
   camera or new arm. The fitter uses host time, with remaining USB latency.
   Type **RELEASE SUPPORTED** only when physically supporting the arm to
   release torque and leave. To recheck a local log, run
   `& $python -m scripts.bouncing.identify --analyze <file>`.

This first experiment measures the body and the visual response. It does
not issue the bouncing policy. No recorded trace automatically becomes a
live motor checkpoint.

### Reading the wrist response

Real logs include a `reversal` diagnostic. It compares measured motion
with [two simulated response families](artifacts/real_bouncing/body07/README.md)
using the confirmed targets. The first part of a probe selects a candidate.
Check `test_mae_deg` on the remaining exchanges. A `gradual` or `responsive`
label describes which short movement resembles the measurements.
`unresolved` indicates insufficient motion or a poor or ambiguous fit.
`incomplete` and `discontinuity` indicate missing evidence. The estimate
cannot determine a servo register value or establish readiness for a strike.
The [profile experiment](artifacts/real_bouncing/control08/README.md)
varies settings in simulation only. In new measurement logs, `profile`
includes the requested acceleration and, when available, the selected
joint's configuration and register readings after hold. These readings do
not verify every write. A fake bus reports synthetic configuration values.
`measured` estimates 95th percentile absolute speed and acceleration from
five consecutive encoder readings at a time. The centered quadratic fit
smooths short peaks over roughly 133 ms at 30 Hz. It cannot measure the
maximum possible acceleration. These statistics do not control the arm.

The `response` section scores next-sample movement of the selected axis.
It uses verified target increments and measured angles. A late exchange,
timing gap or discontinuous reference discards the previous sequence.
The final 30% of valid pairs are scored before each online update.
`mae_deg` is the mean absolute error in degrees, so lower is better.

| Field | Meaning |
| --- | --- |
| transferred | CL651 table response updated with two public CL694 simulation records |
| frozen | Transferred memory after earlier sessions and the first 70% of this session |
| online | Same initialization with continued updates on the last 30% |
| cold | Starts from zero on the current session and continues learning |
| still, last_motion | Predict zero movement or repeat the preceding measured change |

For a transfer check after two attended probes, replay the newer log with
the earlier one as history. Use original timestamped filenames in time order.

```powershell
& $python -m scripts.bouncing.identify --analyze <newer-file> --history <earlier-file>
```

History is opt-in, used in offline analysis only and never mixed between
demo and hardware. The model fits six command increments per joint. The
initial public kernel uses the table sensor timing, so the operating clock
itself can introduce error. `association.extra_intervals` is the best shift
between issued increments and measured changes over zero to five additional
sampling intervals. Zero means the next measurement. Repeated motion can
make several shifts plausible. A missing association indicates insufficient
variation, weak correlation or a gap. Use these numbers for comparisons,
not as measured servo latency or a correction to strike timing.

## Live CL694 shadow

Run `./Start-Bouncing.ps1` in PowerShell or open [Ball monitor](http://127.0.0.1:8790/).
The launcher reuses the running local server. To rebuild the Windows environment,
install `python -m pip install -e ".[real-bouncing,table-tennis,test,data]"`.

1. In the existing LeLab Follower control tab, stop camera previews so the two USB
   cameras are free. Leave the arm controls alone. The monitor uses the saved
   Tabletop View and Arm View camera indices and rotations. Check the labels on
   screen after unplugging or reordering cameras.
2. Choose **Start cameras**. **Ball tracking** toggles the marker and recent
   path independently. Auto learns the appearance of a round candidate.
   Orange and White restrict the search. **Stop cameras** releases the USB
   streams so LeLab can use them again. Closing the monitor also stops capture
   after the last request expires. One monitor tab is intended at a time.

   **Flight learning** works with cameras alone. Start with a fixed side
   view and a vertical drop of a 40 mm ball onto a stationary level surface.
   Green marks a measurement and the dashed ring predicts 50 ms ahead.
   After a measured reversal the display estimates local height, velocity
   and time to the observed level. These estimates assume a fixed camera
   and near-vertical motion. A hand or desk can cause a reversal too.
   **Save 10 s of tracks** stores numbers only under
   `runs/visibility/tracks`. Stop and restart cameras after moving them.
   With fresh joint feedback and no active manual reference, both shadow
   policies can use the learned vertical line. Look for **Learned contact ·
   vertical only**. This assumes a centered drop, sets lateral offsets to
   zero and requires two reversals near the detected blade within 60 ms
   and height agreement within 30 mm. A shifted blade invalidates the
   estimate. The wrist profile remains a provisional fallback. Switching
   observation sources resets both policies. No track controls hardware.
   [Vision comparisons](artifacts/real_bouncing/vision02/README.md)
   explain what was measured.
3. To see live joint angles, use **Agent control → Agent connection details**
   in the active LeLab tab. Enter the session owner in **Link telemetry**.
   The owner stays in page and server memory. While linked, other local monitor
   tabs can see the same readings. Leave the linking tab open. The server forgets
   the link after four seconds without an update. Use **Unlink telemetry** on
   the linking tab to disconnect. Leave agent control disabled. The monitor uses
   LeLab status. If a wrist or joint temperature sampling inconsistency has
   latched a fault and stopped polling, the monitor can also request a read-only
   observation while the arm is free and idle with agent mode disabled.
   It never clears a fault, sends heartbeats, requests a lease, changes torque
   or stages a route.
4. With a stationary ball in view, use **Save held ball**. Repeat without the
   ball using **Save empty scene**. The monitor saves private RGB pairs under
   `runs/visibility/{held,empty}/` as external-first NumPy arrays. For these
   files run `python -m scripts.continual.view_margin runs/visibility` in WSL.
   The separate LeLab JPEG importer below is for previously exported packets.

The [live tracker](scripts/bouncing/cameras.py) uses color and circularity.
Each candidate is a pixel center and radius. The path resets on loss. Read skew
measures host arrival times. Both cameras advertise 30 fps at 640 × 480. **Fast
exposure** requests MJPEG and a short manual exposure with a brighter preview.
This reached about 27–30 fps on this desk, versus about 20 on auto. Disable it
for auto exposure. The stream releases back to auto on normal shutdown. Scene
captures retain the original camera values. Bright, even light helps limit blur.

With **Shadow** on, five traces show proposed increments in degrees per command.
Choose **Live · Goal 16 cm** or **Live · CL694** to compare the two policies
on the same stream. The goal view includes its within-drop drive adjustment.
The two **Sim** options show signed peaks and traces from the same archived
CL694 observations. Only CL694 issued the recorded actions. The goal trace
there is a counterfactual. See [Control 01](artifacts/real_bouncing/control01/README.md)
for closed-loop comparisons. Switch back to **Live** for the latest step and
90-step history. A dash
means no current proposal. A zero means no proposed change. Previous trace
samples can remain visible through a gap. The gripper is never a policy output.

### First test with a ball

1. Keep motor output off. Check any LeLab fault and inspect the setup. Clear
   the keyboard, cables and other obstacles. Support the assembly with the
   paddle level, fixed and visible, and the arm free of load from the support
   shifting. Check that both markers track the same 40 mm ball. Keep the
   cameras fixed. Use **Reset** after any setup change.
2. Under **Vertical drop calibration**, place the ball at the center of the
   paddle. Hold each position still for half a second before clicking.
   Capture contact, lift the ball straight up until its bottom is 10 cm above
   the blade, then check at 5 cm. Use a ruler and avoid hiding the ball.
   The independent midpoint must be within 10 mm in both views. A pose change
   over 1° or a camera mode change pauses this measurement and restores the
   approximate wrist estimate when available. **Use saved pose** loads
   `runs/shadow/drop-line.json` and restores the matching color and exposure.
   Link telemetry before loading it. The UI shows each current angle and
   target that differs from the saved pose. Use this only with the original
   camera positions and grip. Changing a camera angle without changing its
   device index cannot be detected automatically.
3. With the paddle still supported and stationary, release from 10 cm over
   the same spot. Look for a falling height, negative vertical speed and
   proposed joint steps. A short fall can be missed if either camera loses
   sight of the ball. Check for blur, occlusion or an off-center release.
4. Click **Save last 10 s** promptly. The local JSON contains measured markers,
   joint feedback, estimated offsets, timing and proposals. It includes the
   preceding learner reset if needed. No images or owner credentials are in
   the recording. Replay it offline with the filename shown in the UI.

```powershell
.\.venv\Scripts\python -m scripts.bouncing.learner runs/shadow/<filename>.json
```

The replay checks displayed step values to 0.001° from the resampled inputs.
Frame-to-result timing starts at the host wrist read. Camera exposure, USB
buffering, display delay and motor execution are outside this interval.

### What is running

The [shadow adapter](scripts/bouncing/learner.py) reconstructs the 22-stroke
table prior and verifies every command of the archived first online drop
before accepting live inputs. It uses the CL694 reset policy and its internal
60 Hz clock with one optical packet per two ticks. It maps LeLab's calibrated
travel into the proposal limiter and flags poses beyond simulated travel.
Each provisional flight starts from the same prior. Joint updates are
counterfactual because the arm never executes these proposals. They are
discarded at release after a quiet interval, signal loss or after about six
seconds. A normal apex and renewed descent retain the same memory. They cannot
alter the table memory or establish how the real servos would respond.

The [optics adapter](scripts/bouncing/optics.py) brackets wrist arrivals
between tabletop detections and interpolates to the study clock. Before
calibration, both views must see a candidate, but depth comes only from the
apparent wrist radius, the Sandbox wrist profile and a nominal mount.
After calibration each image supplies a height along its measured drop line,
corrected by apparent radius. Horizontal displacement is assumed zero. Both
modes use the estimated ball position relative to the contact plane and
assume zero additional survey twist. These are approximate inputs to the
study's paired-camera channel. Neither establishes full stereo geometry.
Missing detections and long gaps reset the current flight. Encoder samples
older than 200 ms are rejected. These thresholds apply only to shadow analysis.

### Motor interface

[MotorBridge](scripts/bouncing/bridge.py) accepts a five-axis issued increment
and the learner's radian stride for a single step from rest. Output defaults off.
The web service only instantiates `Monitor` and exposes no motor commands.
The separate command adapter requires a healthy, aligned, already holding LeLab
session. It takes fresh feedback and submits direct joint waypoints through
LeLab's existing asynchronous route certification and Apply protocol, preserving
the gripper, applied caps and Cancel/hold. It rejects expired proposals and
unrelated plans. LeLab remains the only serial owner. The adapter has been
tested with a simulated transport only. It is not a continuous 60 Hz servo loop.
The camera markers never trigger motion. A powered drop still requires the
registration and timing work below.

## Offline checks

Start from the root of the `real-bouncing` worktree. Both commands are offline.
They leave the LeLab service, cameras, servo bus and archived studies untouched.

```powershell
.\.venv\Scripts\python -m scripts.continual.real_bouncing
.\.venv\Scripts\python -m scripts.so101_local profile
```

## What should reproduce

[CL694](artifacts/cl694_encounter_repeat/README.md) starts each drop with no drop practice.
The [local replay](scripts/continual/real_bouncing.py) rebuilds the joint memory from
the practice prior and 22 recorded movements in eight CL651 games. It uses the
[CL683](scripts/continual/held_transfer.py) pooled weighting. It checks the number of
motor updates at every request and the end of every game. The original full table
reissue stopped locally at the exact clock comparison in `reply_value.examples`.
This path uses recorded table actions and does not verify the original table decisions.

The original drop auditor reissues each five-joint command from the archived
optical and encoder history. The simulator events are for scoring only.
These are replays of simulated observations, without new rendering or training.

| Starting motor | Flights on four first drops | Verified ticks |
| --- | --- | ---: |
| Table memory with updates | 8, 9, 8, 13 | 957 |
| Same motor frozen | 7, 4, 8, 12 | 793 |
| Cold inverse with updates | 4, 7, 5, 5 | 793 |

Visual learning stays on in all three. The controller still relies on a supplied
alignment, encounter plane and table response. The cloud wrist profile was private.
The local LeLab camera file has a different file hash. Do not overwrite the
pinned artifacts to try a local camera. Use separate output under ignored `runs/`.

## First physical preparation

1. Check the saved LeLab files with `profile`. It reads the sibling
   `../SO-101-Sandbox` by default. Use `--sandbox PATH` for another checkout.
   These files describe a configuration, not connected devices. A different
   wrist alignment ID means the saved camera profile and current alignment
   have different provenance. Verify the mount, directions and registration.
2. Follow the [physical trial plan](artifacts/so101_first_drop/REAL_TRIAL.md)
   for stationary held-ball and empty scenes. With the assembly supported and
   unpowered, check the release region, paddle center and edges. Use a separate
   sample directory for each saved LeLab observation. Keep these files private.

```text
runs/visibility/
  held/001/observation.json
  held/001/camera-0.jpg
  held/001/camera-1.jpg
  empty/001/observation.json
  empty/001/camera-0.jpg
  empty/001/camera-1.jpg
```

The [file adapter](scripts/so101_local.py) reads the format saved by
`SO-101-Sandbox/scripts/agent_control.py` and uses labels to put Tabletop View
first and Arm View second. Override with `--external` and `--wrist`. Each image
must be 640×480. The existing white-ball detector compiles a Linux shared library.
Run this from PowerShell in the project directory.

```powershell
wsl -d Ubuntu-24.04 --exec bash -lc 'source ~/.venvs/fly-connectome-real-bouncing/bin/activate && python -m scripts.so101_local views runs/visibility'
```

Inspect the reported sample indices in each list. Check that each candidate really
is the ball. The timestamp difference is based on browser capture metadata.
It cannot establish exposure synchronization or latency. These static samples
cannot be used as the learner's moving stereo stream.

## Before a powered drop

- Register both cameras and the paddle face in the same frame. Measure the
  attachment, payload, grip, clearance, encoder mapping and fixed-camera pose.
- Record a disconnected fall and measure exposure times, paired detections,
  encoder timestamps, processing delay and bus time. CL694 assumes a 60 Hz
  schedule with a wrist exposure between successive 30 Hz external frames.
  Its reported motor p99 reached 29.17 ms against 16.67 ms per cycle.
- Rehearse proposed commands against recordings before enabling motor output.
  Keep LeLab as the single bus owner and retain its calibrated travel,
  collision checks, thermal and fault handling, communication-loss stop and
  Cancel/hold. The five motor outputs are normalized simulated actions.
  Never send them as raw servo positions or LeLab angle deltas.
- For later comparisons, hold release conditions and camera processing fixed
  across online, frozen and cold starts. Track first contact, qualified flights,
  missed detections and late commands separately.

## Rebuilding the environments

The local Windows environment uses Python 3.12 with CPU Torch and MuJoCo 3.17.0.
Install from the project with `python -m pip install -e ".[data,test,table-tennis]"`.
Use `$env:MUJOCO_GL = "glfw"` before importing older studies on Windows.
For WSL use Python 3.12, a C++17 compiler and the same project with the
`test,table-tennis` extras. Install CPU Torch first. Use LF checkouts for the
archived byte hashes. For a focused check in the activated WSL environment run
`python -m pytest -q tests/test_real_bouncing.py tests/test_view_margin.py`.
