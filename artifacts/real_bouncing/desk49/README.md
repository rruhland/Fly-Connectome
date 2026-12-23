# Desk 49 · Can the arm change pitch without losing the second lift?

**Keep the existing Ready controller.** We could reduce error along the
arm by changing the starting angle for the second stroke. The candidate
did not reliably improve repeat returns. No hardware, camera or live
learner file was used for actuation or updated in this study.

## Hardware evidence from earlier attempts

In the [four archived drops](archive.csv), two showed no pitch motion
by the decision time and one ended after 68 ms, too early to decide.
In the remaining drop the shoulder, elbow and wrist had already received
targets of −0.97°, −2.46° and −1.76° relative to the starting reference.
At 133 ms only the wrist had moved, by −0.26°. Over all 299 ms of
feedback the shoulder and elbow showed no travel and the wrist spanned
2.02°. The proposed correction on that sequence is 0.088° per joint.
It would be unreasonable to rely on this adjustment to solve the first
lift on the desk.

Each target column gives the signed offset of the largest absolute
issued target before the reading or the end of the available short
sequence. Cue columns are encoder displacements relative to the first
active sample. Range columns are peak to peak over all active feedback.
The proposed bias comes from [replaying](../../../scripts/continual/bounce_reach.py)
the saved prefix. No counterfactual movement was measured. The records
do not distinguish drive limits, load, delayed motion and stale feedback.

## Two ways of choosing the starting angle

The [previous pitch test](../desk48/README.md) tried to hold a face
angle while the learner was lifting. Here we translate the projection's
local origin once, then let the original projection act about that
origin. This adds a single increment and shifts the local backswing
allowance on positive axes. The simulated controller still applies the
ordinary equilibrium trim, step and joint limits. Clipping may prevent
achieving the proposed displacement. The inverse still receives the
actual rounded targets. Both candidates use public inputs only.

* **Camera** uses the first visible ascent and the Desk 48 estimate of
  transverse drift. Resolve the correction along pitch and split it
  equally among the three pitch joints, capped at ±1° each. On 144
  projected-mark trials it produced 65 repeats versus 66 for Ready.
  A translation control with opposite shoulder and wrist angles got 66.
  The fixed +1° control cut along-arm error from 60.46 to 51.61 mm on
  71 common third approaches, but upward second contacts fell from
  65 to 59. The correction can arrive too late to finish the backswing.
* **Encoder** uses the first measured response 115–160 ms after activation.
  Negate the mean displacement of the three pitch joints in degrees,
  clip to [0, 1] and apply that many degrees per joint. This lets the
  backswing begin while the first stroke is recovering. A missing sample
  leaves the original policy in charge. Inverted negates the change,
  half scales it by 0.5 and local uses each joint's own lift. Fixed
  applies +1° at the same cue regardless of observed motion.

## Identical starting histories

Each draw in the [matched panels](effects.csv) starts all roles with
Ready's inverse, pitch weight and response bank. Ready alone supplies
experience for the next draw. The [audit](../../../scripts/bouncing/reach_audit.py)
checks that the history indicators and decision evidence agree and
that issued targets do not differ before the cue. On the rendered panel
it also replays the opening measurement from each completed joint log.
No candidate diverged before the first hit in these matched panels.

| Input | Role | Along-arm error, mm | Second hit up | Repeat | Three-hit |
|---|---|---:|---:|---:|---:|
| 168 projected marks | Ready | 62.29 | 111 | 86 | 14 |
| | Encoder | 58.52 | 111 | 84 | 19 |
| | Half | 59.50 | 110 | 84 | 17 |
| | Fixed | 57.30 | 107 | 80 | 17 |
| 144 rendered | Ready | 45.15 | 88 | 63 | 16 |
| | Encoder | 41.78 | 82 | 60 | 11 |
| | Half | 42.68 | 88 | 65 | 15 |
| | Fixed | 42.52 | 75 | 55 | 11 |

Second-hit counts require upward speed above 10 mm/s. Along-arm error
is the mean absolute component on approach three, including edge misses.
These diagnostics use the same 135 and 117 approaches in each role,
respectively, with a cue before all second hits and a third approach in
every role. Simulation truth is used only for scoring. Return counts use
all attempts. They require two or three active hits with a rise of at
least 45 mm and upward paddle speed above 10 mm/s, then a settled
return. Passive contacts may intervene.

With rendered images the full adjustment gained two repeats and lost
five. The three-hit comparison gained two and lost seven. All five net
three-hit losses were in changed-grip tests. Half gained three repeats
and lost one, but lost a three-hit return on net and did not improve
repeats on projected marks. A smaller miss along one axis is insufficient
if the blade is still descending or the next contact misses across it.

## Continuing with separate histories

[All 14 panels and seeds](scores.csv) include separate controls for the
table-derived inverse and its updates. In controls and pixels each
variant retains its own history according to its learning rule. All
controls except Ready, table reset and hold use the encoder shift.

| Input | Role | Settled | Repeat | First two | Changed grip | Three-hit |
|---|---|---:|---:|---:|---:|---:|
| 192 projected marks | Ready | 182 | 92 | 21 | 39 | 20 |
| | Encoder | 182 | 90 | 21 | 39 | 26 |
| | Frozen | 181 | 94 | 22 | 39 | 27 |
| | Rotated labels | 183 | 95 | 22 | 39 | 27 |
| | Fresh | 181 | 93 | 22 | 38 | 27 |
| | Cold | 181 | 0 | 0 | 0 | 0 |
| | Table reset | 117 | 1 | 0 | 1 | 0 |
| | Hold | 179 | 0 | 0 | 0 | 0 |
| 192 rendered | Ready | 182 | 94 | 22 | 53 | 20 |
| | Encoder | 180 | 93 | 22 | 52 | 22 |
| | Frozen | 180 | 88 | 21 | 50 | 20 |

First two and changed grip count repeats within those subsets. Fresh
restarts the inverse and response bank but still uses prior pitch
weight. The encoder version lost four repeats against frozen on
projected marks with no gains. On rendered inputs it gained nine and
lost four, leaving three net gains without the strongest drive group.
Compared with Ready, the rendered candidate gained three and lost four
repeats, and its two extra three-hit returns disappeared after removing
the best group. There is no consistent advantage to this intervention.

Ready got 21 repeats in 72 rendered 20 FPS drops and 73 in 120 at
30 FPS. Frame rate selects different drive groups and draws here, so
this comparison cannot isolate a camera-rate effect. The rendered
table stream uses an archived room, simulated ball blur, camera motion
and a simplified hand. The wrist view is synthetic. The camera pose
changes again after five attempts. None of these runs demonstrates
physical bouncing. The next useful comparison would hold the exact
drive and release fixed while varying exposure timing and the measured
delay before the wrist starts moving.

## Reproduction

Run one command per distinct study and first seed in scores.csv.
Use --reverse and --transfer for true columns. A blank FPS means
--synthetic. For rendered runs use the listed FPS and the zero-based
background index in the local archive. For example

```powershell
$env:MUJOCO_GL = "glfw"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$room = (Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name)[9].FullName
python -m scripts.bouncing.reach_score timing --first 221400 --count 7 --synthetic --out runs/desk/example.json
python -m scripts.bouncing.reach_score fork_view --first 222800 --count 6 --reverse --fps 20 --background $room --out runs/desk/view.json
python -m scripts.bouncing.reach_audit runs/desk/view.json
python -m scripts.bouncing.unwind_audit runs/desk/example.json
```

Use reach_audit for matched histories only, one study family at a time.
Use unwind_audit for all return scores. Prior denotes Ready. Relative
uses the camera in pilot and the encoder elsewhere. Gains, losses and
without_best compare against prior per file. Decisions and nonzero
count cues and proposed shifts before command limiting.
