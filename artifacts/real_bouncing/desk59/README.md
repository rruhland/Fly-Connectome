# Desk 59 — measured feedback on the black-face grip

This is an attended hardware experiment on `real-bouncing`. There is no
verified run of sustained active bouncing. Numeric traces and checkpoints
stay in the local `runs/ready` directory. No training job is required.

## Run and compare

Use [Reactive 4](../../../Bounce-Reactive.cmd) with ordinary Ready, black
face level, full table view and the wrist camera rotated left by the app.
The ball must be visible from both cameras during the pause. This grip
uses the observed paddle center, apparent ball size and a stationary
hold on each attempt. Arbitrary camera motion, mount changes and loss
of both views remain limitations. Relaunch for another camera profile.

[Predictive 2](../../../Bounce-Predictive.cmd) and
[Predictive 3](../../../Bounce-Continuous.cmd) preserve the earlier
comparison modes. All three launchers request 100°/s for the stroke,
400 raw arm output, 150 gripper output and 35°/s for Ready return.
These are settings. Servo speed, acceleration under load and achieved
displacement must be read from the physical trace.

The controller observes cameras, joint positions, acknowledged references
and public outcomes. The saved CL694 table motor and local updates produce
five direct joint increments at 30 Hz. The gripper holds its reference.
Camera sampling, evidence for release, adaptation, pitch allocation, travel
limits and servo rounding all affect what reaches the arm. There is no
per-frame Cartesian trajectory solver. Ready loads the matching local
checkpoint and records measured feedback for later drops.

Reactive uses recent table coordinates or a dated wrist height when the
table loses the ball. It omits the extra ballistic extrapolation and
scheduled return strike. It retains the original learned interception
model and its opening time allowance. A measured rise can start recovery.
An optical gap holds the last reference pending observed recovery. A gap
in both streams can still end a drop. The desk input is vertical height at
the held center. Sideways motion helps validate tracks but does not give
the learner a lateral steering target yet.

## What the arm did

The 100°/s and 400 test lift reached an estimated 166 mm/s, 19 mm
of travel and no observed output saturation. At 70°/s and 300, two
earlier lifts peaked at 119 and 126 mm/s. Changing grip and support
prevents attributing that difference to one setting.

Six JPEG monitor drops had a median 48.0 ms from host table frame return
to first verified goal. The first two direct Predictive 2 drops took
21.4 ms by that metric, followed by 24.2 ms on one Predictive 3 drop.
There were also untriggered falls. These small groups differ in timing
logic. Neither measurement includes camera exposure and USB delivery.
Both cameras delivered around 20 FPS in the Reactive session.

Four first-generation Reactive starts produced the following traces.
The height and speed estimates use local forward kinematics. The plane
crossing is a retrospective estimate with about a frame of uncertainty.
It does not establish the actual instant of contact.

| Drop | Initial wrist goal change | Estimated crossing from trigger | Peak measured lift | Peak upward speed | End |
|---|---:|---:|---:|---:|---|
| 10 | −2.99° | 22 ms | 20.7 mm | 176 mm/s | Lost track |
| 11 | −0.70° | 42 ms | 4.8 mm | 47 mm/s | Lost track |
| 12 | −1.76° | 32 ms | 106.4 mm | 531 mm/s | Timing gap after 635 ms |
| 13 | −1.41° | 26 ms | 55.5 mm | 342 mm/s | Lost track |

Across the 58 active exchanges, median servo status took 10.00 ms,
observation 0.39 ms, choice 0.43 ms, conversion 0.048 ms and write with
verification 6.22 ms. All four first commands were acknowledged within
11 ms of detection. Sustained elbow displacement of at least 0.25° first
resolved around 100 ms. At estimated arrival the computed lift was
0.0–0.1 mm. Sensor age, late detection and loaded response dominate
the opening problem. The response metric includes sampling, small target
changes and the motion threshold. It is not a firmware latency measurement.

On drop 12, a visible rise triggered a recovery, followed by another lift.
By 399 ms all three pitch targets reached −8° relative to the start while
encoders were still catching up. The paddle normal ultimately rotated
about 25°. The original timing error did not preserve the failed sample.
New logs keep the interval and duration of the status read separately
from the list of acknowledged commands.

## Damping and controls

Reactive 2 preserves the opening, then limits how fast a command grows
from the last accepted increment. Upward increments taper with the
combined pitch, estimated height and remaining distance between encoders
and references. The experimental bands are 6.5°, 38 mm total and 24 mm
pending. They apply after the opening and before servo rounding. They
are local approximations, not guarantees on actual paddle motion.
An opposite proposal can brake immediately. A zero proposal stays zero.

Applying the filter to the 13 recorded target sequences, with the original
encoder feedback fixed, preserved all openings. The identity pass recovered
all 177 goal vectors. RMS changes in pitch steps improved on eight traces,
tied on four and worsened on drop 10. On drops 12 and 13 the peak modeled
goal height fell from 102 and 64 mm to 29 and 30 mm. Estimated maximum
goal tilt fell from 24.0° and 12.6° to 6.5° and 6.3°. These are filtered
commands only. The physical response and additional ball contacts cannot
be inferred from this comparison.

Before the Reactive session, replay of nine 100°/s drops gave 35 repeated
rounded targets in 91 usable exchanges. One additional inverse read on
a measured descent reduced this to 31. Freezing the learner at the start
of each drop changed three commands, while freezing at the acquired
table motor changed 14. This isolates changes to readout with a fixed
history. It does not show that online learning improved bounce count.
The archived reset-zero table trace also had 40 repeats in 99 exchanges.
Smoothness in video alone cannot identify the policy or the command rate.

## Optical tests

One Predictive 3 miss showed a partial fall in both views followed by a
blank table frame and further wrist descent. A wrist-only rule without
attachment checks introduced false starts. Reactive requires fresh,
distinct observations and visual separation from the hand on both
checks for this fallback. The old missed log lacks the necessary patches,
so only the motion part can be checked on that exact drop.

On fresh rendered scenes with multiple visibility masks, both versions
detected 122 of 144 drop conditions. One was earlier. Both fired on 10
of 192 non-drop conditions. No additional or earlier false starts appeared
with the guarded rule. These are correlated rendered conditions. A
separate earlier detector remains offline. In small-ball blur trials,
recovery increased good falling detections from 1,872 to 1,913 of 2,000
with one additional bad detection. Stationary and absent cases were
unchanged in 4,000 trials.

The optional predictive bridge reduced mean absolute height error from
51.36 to 21.86 mm on 82 masked sightings in 18 older logs. Hiding the
previous frame gave 24 usable cases out of 68, with 22 gains and two
losses. These are image-derived comparisons on limited data.

## Reactive 2 hardware and Reactive 3 changes

Reactive 2 recorded three more starts. Peak encoder-derived lifts were
26.9, 39.8 and 33.1 mm. The first ended after a 43.4 ms status read
put the interval at 67.2 ms. The other two ended on optical expiry.
Two subsequent held windows closed on idle gaps before a release was
recorded. Their duration and cause are unknown. Both returned to waiting.
Reactive 3 preserves the optical history across short sample gaps of
8–85 ms only before play and after a verified stationary, unwritten target.
The ordinary 16–55 ms interval still applies during movement. An idle
gap test at 67 ms covers release, replay, return, and a subsequent drop.

Five of the first seven Reactive traces had enough simultaneous table
marks to estimate the first apparent clearance increase. It ranged from
24.8 to 28.5 mm, median 26.6 mm. The first two were obscured. Ball radii
grew over 60% late in the final two traces as the blade disappeared,
consistent with a large change in depth or detection error. The observed
rise cannot establish how much energy the paddle contributed.

The PAN motor updates on encoder responses. Its inherited height and
direction adjustments are disabled, and its table effect uses an approach
cue. Reactive 3 adds separate camera feedback. A near-blade trough must
be followed by the ball moving up and separating from the moving blade,
then a visible descent and closing gap. Scale only upward pitch proposals
during that return according to the observed shortfall relative to the
existing 16 cm goal. The multiplier is bounded to 0.75–1.5, before
travel limits and damping. Loss of evidence clears the gain. The effect
is per flight. The learned joint response still persists across attempts.

Comparing this feedback with damping alone on fixed histories changed
five rounded pitch proposals across drops 15 and 16, none by more than
0.264° per joint. The other five traces had unchanged rounded pitch
commands. This does not fix a late first stroke. Across 126 usable
exchanges, freezing motor adaptation at each drop changed 59 commands.
Freezing at the table motor changed 76. The learned commands are changing,
but the counterfactual replays cannot demonstrate better outcomes.

## Reactive 3 hardware

Four active strokes around 20 FPS measured peaks of 23.5, 37.4, 21.1
and 37.3 mm. The first three estimated crossings were only 19, 34 and
12 ms after detection. The fourth had no usable crossing estimate. The
new height rule registered six apparent returns, including two on each
of the first two attempts. These are changes in observed separation.
They do not establish six ball strikes.

One other release lost both ball marks after a partial descent. It lost
the lock, emitted no stroke, and reacquired on the next attempt. That
attempt preserved the lock across 57 and 10 ms stationary read intervals
and updated the local checkpoint to 31,865 motor updates. Separately,
a 43.2 ms status read interrupted active drop 19 after 367 ms.

The last trace reached about 37 mm and stayed there for roughly 0.7 s.
The moving blade and ball stayed within a few millimetres of apparent
contact. The recovery rule depended on separation and the added height
gain could only adjust an existing proposal. The wrist also rolled 7.3°
late in the attempt despite a fixed lateral coordinate in the desk input.

## Reactive 4 recovery from a stalled lift

The controller can now relax a raised target even when the ball fails
to separate. It requires two distinct, recent observations near the
moving face with little change in separation. The encoders must show
more than 8 mm of estimated lift and the reference more than 10 mm.
This branch uses proportional joint corrections toward the original
reference, up to 0.68° per exchange. A new observed clearance over 23 mm
returns control to the regular proposals. Optical holds still take
precedence. An unload changes the policy output and is logged separately.
It cannot supply a new upward strike by itself.

On fixed tapes the correction preserved all 11 Reactive openings. It
engaged on five traces, including the three latest long holds. The fourth
Reactive 3 attempt in this table is the last successful trigger after
the missed release.

| Reactive 3 stroke | Correction onset | Last original goal height | Last revised goal height |
|---|---:|---:|---:|
| 17 | 466 ms | 29.1 mm | 1.6 mm |
| 18 | 467 ms | 36.9 mm | 0.0 mm |
| 19 | No correction | 19.8 mm | 19.8 mm |
| 20 | 400 ms | 37.3 mm | 0.0 mm |

This comparison keeps the original joint measurements and detections,
then integrates the alternate rounded goals. Stroke 18 and 20 peak
goals also fell by roughly 10 mm. How that affects ball energy and
later release timing requires a physical test. Earlier responses to the
initial fall, physical roll stability and depth tracking remain open.

## Reproduce locally

Run from the repository root with the local environment and recordings.
The joint report checks recorded controller replay before writing the
interactive chart and CSV. Select a drop and joint in the report. The
encoder sample precedes that row's new target. Motion and goal deltas
have separate origins to remove static sag. Hold and return to home are
separate from the active stroke.

```powershell
$env:MUJOCO_GL = 'glfw'
.venv\Scripts\python -m scripts.bouncing.joint_report --speed 100
.venv\Scripts\python -m scripts.bouncing.pipeline_audit --speed 100
.venv\Scripts\python -m scripts.bouncing.lift_audit
.venv\Scripts\python -m scripts.bouncing.lift_audit --unload
.venv\Scripts\python -m scripts.bouncing.flow_audit --controls --detail
.venv\Scripts\python -m scripts.bouncing.clearance_audit --summary
.venv\Scripts\python -m scripts.bouncing.flight_bridge_audit
.venv\Scripts\python -m scripts.bouncing.measured_audit --small --first 268200 --count 8 --cases dash brake plunge fast fall open follow
.venv\Scripts\python -m scripts.bouncing.sighting_audit --blur 18 --first 256100
.venv\Scripts\python -m scripts.bouncing.sighting_audit --blur 82 --first 256300
```

These audits collect local files at run time. Restrict the input folder
to the original cohort to reproduce the fixed counts as new drops accrue.
