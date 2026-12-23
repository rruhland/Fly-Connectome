# Desk 63 — Reactive 7

The [two recorded attempts](../desk62/README.md) exposed a premature
activation, optical loss near the first rebound, drift toward the tip and
oscillating joint commands. Reactive 7 changes the desk adapter around the
same CL694 motor learner. The existing checkpoint, 30 Hz command loop,
100°/s setting, output 400 and normal return remain in use. No trajectory
is queued. There is no measurement of sustained physical bouncing yet.

## Changes

* [Release](../../../scripts/continual/bounce_grip7.py) shares evidence
  that the hand is carrying the ball across the wrist and table paths.
  A fresh descent seen by both cameras can clear the previous attachment
  signal. A jump back to the original column after two displaced marks
  invalidates the lock. The app reacquires a stationary ball.
* [Recovery](../../../scripts/continual/bounce_reacquire7.py) can wait
  beyond 120 ms after a gap when a centered ball has reappeared. It can
  hold through 180 ms and consider a measured pair through 210 ms. No
  new target is sent while waiting. The latest ball mark must be within
  65 ms to resume. When the paddle is blurred, an independently timed
  wrist observation must corroborate the high table mark. Near the apex,
  a visible separation from the moving paddle and a wrist rise can also
  identify a return across a single missing frame.
* [Coordination](../../../scripts/continual/bounce_smooth7.py) shares a
  concentrated lift across parallel axes while respecting total commanded
  lift and pitch. The first wrist contribution keeps at least 75% of its
  size before clipping. On reversals, a joint normally retains its last
  goal for one read while the other joints can keep moving. A fresh turn
  seen on both cameras allows a small immediate upward change if the
  current learner asks for it. Opposing measured movement limits the ramp.
  No extra motion is requested just to keep the arm looking active.
* [Lateral feedback](../../../scripts/continual/bounce_lateral7.py) checks
  for a narrow handle on one side of the resting blade across at least
  three separate frames. After an observed rise, the current displacement
  and speed along that axis enter CL694's packet. The pitch direction
  comes from the arm tangent at the measured pose. A bounded adjustment
  of face angle counters the offset and drift. Its change is shared across
  pitch joints before damping, up to 0.54° total per new image and a
  nominal 1.20° total bias. The vertical estimator, release and recovery
  decisions still use their original camera coordinates. The local gain
  is experimental. [CL638](../../cl638_survey_steering/README.md) supports
  the direction of the response in simulation. [Desk 48](../desk48/README.md)
  found wrist roll alone did not improve repeats. Depth, spin, severe
  foreshortening and objects resembling a shaft remain limitations.

## Tests against the recordings

**Release.** The detector rejected the start of 39 and preserved the
other 30 logged reactive trigger times and both idle records. Recomputing
hand motion from the saved JPEGs at the original detections reproduced
the old false release and blocked it through the available footage.
Re-detecting everything on compressed pixels moved one mark by 4 px
and failed to reproduce the original bug. Attempt 39's eventual physical
drop is outside the clip. We cannot measure its new trigger timing.

In 384 development cases with real hand patches, including skew and
missing observations, both versions detected 72/96 free drops at the
same times. Triggers while carried fell from 2/288 to 1/288. On 144
separate cases both detected 31/36 free drops and both still triggered
on 2/108 carried movements. Fast hand motion can still fool this detector.

**Recovery.** Across 25 recorded gaps the isolated change lost no prior
recovery. Attempt 36 resumed at +200 ms. Attempts 11, 34 and 38 had enough
evidence to wait one more read but lack video beyond the old end. Glare
in 35 did not extend the wait. In 40 the recorded ball at +199 ms and
the next table and wrist images at +248 and +239 ms permitted a return at
+268 ms using the logged 8.43 ms processing p95. The same result held
at 15 ms. At 25 ms it resumed at +302 ms. The measured vertical speed
from those two marks was +0.456 m/s.

**Combined replay.** Reissue the original logs, then run each candidate
with its own rounded targets and the same observations and initial
motor memory. The comparison uses attempts 24–40, excluding a first-write
timeout and the blocked false start. Reactive 6 is also run on the nine
earlier Reactive 5 tapes. Only the two clips have images of the handle.
Older numeric records assume the same tip-right view. Both clips gave the
correct tip direction and changed sign after mirroring. The three reads
beyond the end of 40 are excluded from motion averages.

| 15 usable recordings | Reactive 6 | Reactive 7 | 7 without side cue | 7 frozen motor readout |
|---|---:|---:|---:|---:|
| Opening commands using all three lift axes | 11 | 15 | 15 | 15 |
| Adjacent reversals over 0.18° in both directions | 10 | 0 | 0 | 0 |
| All adjacent sign changes | 36 | 4 | 1 | 4 |
| Mean RMS change in pitch increments (°) | 0.355 | 0.301 | 0.292 | 0.302 |
| Unchanged pitch steps in the first five reads | 19 | 20 | 21 | 20 |
| Estimated target lift after three reads (mm) | 20.1 | 20.8 | 20.8 | 20.8 |
| Peak estimated target lift (mm) | 27.5 | 26.4 | 27.2 | 26.3 |

Step changes improved on ten, tied on two and worsened on three. The
frozen comparison attributes most of the smoothing to command handling.
No gain from online learning is established here. Side feedback adds
some variation compared with disabling it. The center and height outcomes
after changing the commands require physical testing.

For 40 the first recovered offset was +24 mm toward the tip and the
measured drift was +159 mm/s. With the terminal encoder reading fixed
after +235 ms, the three lift axes each requested +0.527°, +0.352° and
−0.176° at +268, +302 and +335 ms. Positive here lowers the paddle.
These are hypothetical proposals. Exposure delay and real feedback can
change the actual sequence.

The separate coordination audit also reduced RMS changes on ten earlier
recordings from 0.316° to 0.272°. On that set unchanged opening steps
increased from 12 to 15. A servo model fitted on other drops estimated
pitch acceleration RMS of 159.5 to 150.8°/s² for the nine Reactive 5
tapes and 188.5 to 188.0°/s² for seven Reactive 6 tapes. The latter is
essentially flat. The metric for commands cannot establish mechanical
smoothness, tracking accuracy or a repeat bounce.

## Repeat offline

Run these commands from the repository root in the local virtual
environment with the private Ready records and hand patches present.

```powershell
python -m scripts.bouncing.grip7_audit --stress --count 16
python -m scripts.bouncing.grip7_audit --stress --first 703000 --count 6
python -m scripts.bouncing.reacquire7_audit
python -m scripts.bouncing.smooth7_audit --controls --detail
python -m scripts.bouncing.smooth7_audit --earlier --detail
python -m scripts.bouncing.reactive7_audit --controls
```

For an attended test see the [launch and replay instructions](../../../REAL_BOUNCING.md).
Keep the same black-face grip and lighting. Check the tip direction,
whether the rise stays over center, motion on the next descent and return
to the original pose. Keep recordings and learner state local.
