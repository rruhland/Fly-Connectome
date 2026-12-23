# Desk 06 · Repeating a lift without carrying too much pitch

**Decision.** Use a response-dependent correction in the next Ready session.
Keep the original first stroke, motor checkpoint, limits and return routine.
This is a simulated improvement over the previous Ready policy. The physical
arm has yet to demonstrate repeated bounces. The comparison against a frozen
motor is close.

## Why change the request?

On a development drop (95226, bright), the blade rose at 0.519 m/s at
contact, the ball climbed 191 mm, and the arm kept lifting. The returning
ball met a descending face at −0.326 m/s and rose only 28 mm. Limiting
all joint excursions helped on responsive drives and could remove useful
travel under load. Development also tried damping based on current
displacement and immediate tracking gain. These measures could respond too
late to the first command or mistake delay for a weak drive.

The [pitch correction](../../../scripts/continual/bounce_pitch.py) uses
the first written target at least 1° in combined shoulder lift, elbow and
wrist flex from the starting reference. It measures the signed total
encoder change in that direction 83–117 ms later, from the actual loaded
starting position. A short trace or an implausible jump supplies no update.
For the next drop the blend increases linearly from zero at 0.65° travel
to one at 1.45°. This is a short-term estimate of response, not a fit of
torque, mass or inertia. The thresholds come from development simulations.

At full blend the requested sum of the three angular offsets, s, becomes
3° tanh(s / 3°). The correction is shared equally in radians before the
final exchange and joint limits. This keeps differences between axes before
clipping. The other two axes and gripper receive no correction. There is
no added stroke, probe, scripted phase or contact input. The learner still
fits against the issued reference. A new Ready session resets the blend.
Version 3 desk logs include the applied weight and measured travel. Replay
also accepts earlier logs with no pitch field.

## Matched offline evidence

Run with the local project environment and sibling Sandbox test fixture.
All commands use the fake bus. One row per seed per controller uses the
same delayed marks model, noise draws, contact physics and drive settings.
The simulator supplies marks, not camera pixels. Each controller has its
own closed loop, so marks can differ after movement. No simulation state
enters the controller. World events are scored only after the run.

```powershell
python -m scripts.bouncing.pitch_score
python -m scripts.bouncing.pitch_score --reverse --start 95500 --out runs/desk/pitch_rev.json
python -m scripts.bouncing.pitch_score --transfer --start 95700 --count 12 --out runs/desk/pitch_grip.json
```

Each run starts with separate histories. The first two runs use eight
drops per drive in opposite orders on disjoint seeds. The third uses
12 per new drive with altered mount error, leverage and unequal pitch
contributions. It includes one stuck shoulder, a wrist-only lift, dim
20 Hz views, delayed commands and backlash. The first two drops after
each of 21 drive changes produced 9 repeats versus 6 previously.

An assisted hit requires an active controller, upward surface speed
above 0.01 m/s at contact and a subsequent rise of at least 45 mm.
Repeat and triple count **drops** with at least two or three such hits,
which need not be consecutive. Band counts **rises** of 120–200 mm.
Up counts upward first contacts. Edge counts trials ending in lateral escape.

| Controller, 224 drops each | Up | Repeat | Triple | Band | Assisted band | Edge |
|---|---:|---:|---:|---:|---:|---:|
| Passive hold | 0 | 0 | 0 | 57 | 0 | 131 |
| CL694 reset | 11 | 1 | 0 | 31 | 8 | 132 |
| Previous Ready, carried inverse | 113 | 40 | 3 | 94 | 71 | 161 |
| Always flatten, carried inverse | 127 | 41 | 9 | 116 | 95 | 149 |
| Adaptive, carried inverse | 121 | 48 | 10 | 121 | 98 | 167 |
| Adaptive, fresh table start per drop | 127 | 43 | 10 | 113 | 92 | 159 |
| Adaptive, frozen table motor | 127 | 46 | 11 | 113 | 92 | 158 |
| Adaptive, cold motor | 2 | 2 | 0 | 28 | 1 | 152 |

The release cue fired on 217/224 with zero premature triggers in these
drop trials. All adaptive controls carry the response estimate. Only
the carried variants retain inverse updates between drops. The cold
control uses the existing pan_cold route. The reset control uses the
original table policy in the same observation harness.

| Panel | Repeat old → new | Gained / displaced | Band old → new |
|---|---:|---:|---:|
| Forward, 64 | 15 → 13 | 3 / 5 | 27 → 36 |
| Reverse, 64 | 6 → 14 | 11 / 3 | 20 → 22 |
| Changed drives and grips, 96 | 19 → 21 | 10 / 8 | 47 → 63 |

Repeat gains over frozen were 12 with 10 displaced. The motor learning
advantage is uncertain. Removing the largest band gain over previous
Ready still leaves 25 extra target rises. The adaptive motor lost more
balls off the edge than fixed flattening, and passive hold achieved
more third contacts than either. The slow and stalled profiles together
produced only one repeat out of 32 for the adaptive learner. Lateral
control and wrist-only response remain open problems.

## Private evidence, separate from the table starts

Using a read-only copy of the local 2,635-update checkpoint as initial
memory for the three carried variants on seeds 95600–95663 gave 22
adaptive repeats versus 13 previous and 14 fixed. Band totals were
31, 23 and 30 respectively. This is still simulation. The checkpoint
and personal numeric recordings stay local.

The four original physical logs replayed 251 exchanges. Two provided
usable early pitch measurements of 0.00° and 0.26°. Both would retain
the original stroke. The other two lacked a qualifying interval.
The archived movements cannot establish the outcome of a changed
command. No device was opened for this study.
