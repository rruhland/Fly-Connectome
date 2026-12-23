# Desk 60 — What delayed the first lift?

The operator reported misses, short choppy strokes and no sustained
bounce. At 100°/s and output 400, three Reactive 4 starts were captured.
The logs cover activated attempts. They cannot count releases that never
locked or started. The local checkpoint reached 34,970 motor updates.

## Measured response

The first accepted wrist increment was −1.758° each time. No pitch encoder
showed upward movement through the sample at 66–68 ms. The wrist then
moved about half a degree by 99 ms. The estimated paddle lift at that
point was roughly 2 mm. The later peak overstates the available lift at
the first encounter.

| Local drop | Frame return to verified goal | Wrist motion at 99 ms | Estimated lift near 100 ms | Peak lift | Peak upward speed | End |
|---|---:|---:|---:|---:|---:|---|
| 21 | 22.32 ms | −0.53° | 2.19 mm | 30.8 mm | 193 mm/s | Lost tracking |
| 22 | 18.86 ms | −0.53° | 2.19 mm | 24.5 mm | 152 mm/s | Feedback interval |
| 23 | 20.12 ms | −0.44° | 1.83 mm | 22.0 mm | 135 mm/s | Lost tracking |

Times start at host receipt of the triggering image or the status sample
that activated the learner, as indicated. Image exposure and USB delivery
are upstream. The position read happens near the start of a status request
and the sample timestamp is at its end. These are sampling windows, not a
measurement of intrinsic motor latency. Early lift uses the local pitch
tangent. Peak values use the arm model and encoders. Contact timing remains
uncertain. The archived CL694 reset runs had some simulated movement by
33 ms after a first upward request. They used different initial conditions.

In 14 Reactive logs the median camera return to verified goal took 20.56 ms.
Starting a status read on receipt of an image instead of the existing idle
schedule would save a median 0.21 ms with 0.5 ms dispatch cost. Waiting
for processing to finish before starting status would take a median 27.78 ms.
In drops 21–23, command selection took 0.62–0.77 ms and conversion took
0.04–0.06 ms. The scheduler and joint conversion remain unchanged.

A 42.45 ms status read 632 ms into drop 22 stretched the sampling interval
to 64.97 ms. Two earlier attempts have similar logged interruptions.
A separate 240-sample torque-off check using the same status, limit and
goal reads measured a median of 10.11 ms and one 43.71 ms read. The owner
discarded one wrist roll temperature outlier after three confirmations,
spaced 10 ms apart. This reproduces the delay but cannot identify the cause
of the earlier interruptions. Slow reads now log the joint, outcome and
number of checks when available. The existing verification and deadlines
remain in effect.

## Reactive 5

* After returning, build the blade reference from at least three distinct
  table frames received after settling. The previous rolling window could
  include the elevated blade. Drop 22's saved reference was 19 pixels
  above the observed held center. At its ball scale that corresponds to
  roughly 28 mm of height error. Start the ordinary release detector only
  after acquisition.
* Keep the current release rule. On a detected descent the earlier wrist
  frame can now confirm the existing opening boost when the next table
  image shows a clear fall. A blank intermediate table mark stays blank.
  The new check requires distinct wrist times and rejects reversal. This
  changes the size of the first upward command only. Speed, output,
  3° opening limit, subsequent 1.75° limit, damping, return and learning
  are unchanged. On a false release the stronger movement is possible.
* Record hand motion evidence for early wrist movement after the attempt.
  Only numerical and categorical results are saved. The last apparent
  descent without a lock goes to `runs/ready/waiting/unlocked.json`.
  It could be a hand. The active learner never consumes this diagnosis.

In command replay the new opening changed the first wrist step to −2.989°
and elbow step from −0.176° to −0.440° on drops 21 and 22. Drop 23 stayed
at the standard lift. All three were development examples. The earlier
11 openings were unchanged. The 42 ms earlier wrist cues on drops 21
and 22 lacked recorded hand separation. Neither advances the release.
An earlier detector experiment gained 48 ms on one older drop and missed
the known waiting failure. Even its strictest variant added one trigger
in 144 rendered held or hand-motion trials. It stays offline.

Two additional rendered panels used 14 or 22 ms of exposure skew and
independent missing marks. The existing trigger fired in 78/96 falls and
7/288 held or hand-motion cases. The new confirmation would amplify nine
additional falls and zero additional held cases. The original simultaneous
confirmation already amplified four of those seven false triggers.
These are synthetic observations with idealized wrist marks. Physical
performance and contact remain unverified.

A separate offline comparison shared existing upward pitch between axes
using prior responses. Fitting servo hypotheses on the first seven traces
and scoring the next seven improved modeled 100 ms lift on all seven,
without advancing the first resolved movement. It remains offline. All
comparisons use fixed earlier feedback and controller memory. They do
not measure gains from learning, closed-loop outcomes or repeated bounces.

## Reproduce with the local numeric records

Use the original 14 Reactive drops through 23 for fixed cohorts. The hand
patch folder and waiting example are local. The joint report replays the
recorded version of each controller before rendering.

```powershell
$env:MUJOCO_GL = 'glfw'
.venv\Scripts\python -m scripts.bouncing.joint_report --speed 100
.venv\Scripts\python -m scripts.bouncing.ready_latency_audit
.venv\Scripts\python -m scripts.bouncing.first_motion_audit
.venv\Scripts\python -m scripts.bouncing.early_optical_audit --waiting runs/ready/waiting/locks/1798048394690251700.json --first 273100 --count 8 --hands runs/visibility/held
.venv\Scripts\python -m scripts.bouncing.early_optical_audit --first 273200 --count 8
.venv\Scripts\python -m scripts.bouncing.early_optical_audit --first 274300 --count 16 --hands runs/visibility/held --offset
.venv\Scripts\python -m scripts.bouncing.early_optical_audit --first 274400 --count 16 --offset
```
