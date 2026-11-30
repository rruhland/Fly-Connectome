# TT232 — The learner stores the stroke, not its early preparation

On TT228’s paid, powered-answered 12968 movement, the first actual
motor change was tick **31** (0.517 s), **210 ms before** the far impact.
Two raw inward views were first usable at tick 46. The registered public
forecast was first usable at tick 50. The arm's real contact was at
1.296 s and 21.13 mm from the blade center.

The ordinary learning rule, applied to that exact imaged and physically
paid tape, would store anchors at tick **69 and 72**, retaining actually
issued joint references only from **69 through 92**. All **38** nonzero
earlier commands at ticks 31–68 would be absent from the new motor
fragments. The motion achieved by past commands can be reflected in an
anchor’s encoders, but this does not store how to reach it early. This is
a counterfactual application of the deployed credit rule, not a claim
that the teacher actually modified the deployed bank or that every one
of the 38 omitted commands was necessary.
[Exact teacher credit coverage](teacher-credit.json) ·
[Independent imaged teacher](../tt228_stock_depth_teacher/camera-lesson.json.gz)

## What the ordinary learner records

In ordinary online control, the last 150 frames of observed p/v,
encoder positions, prior reference and actual clipped sent reference
are in a temporary buffer. The actual own legal return reward calls
`Carried.keep` → `Credited.keep`. The apparent racket reversal is
located from public inbound/outbound fits. An anchor must be within
21 to 3 control ticks *before that optical reversal*, with
`vy < −0.9 m/s` and `y < −0.62 m`. Starting from every third qualifying
sample, memory keeps a normalized optical/encoder/reference-lag key
and its next 21 sent joint references, including the reference issued at
that anchor. It pads with the last available reference if needed.
A longer buffer alone would not make the missing choices eligible.

Across 46 paid returns with complete original stereo and exact native
clocks in TT126, the first stored sent reference was typically:

| Physical or optical reference event | First retained control minus event, median |
|---|---:|
| Actual far impact | +426 ms |
| First standard inward estimate after far separation | +367 ms |
| Actual near bounce | +11 ms |
| Actual own impact | −248 ms |

Sixteen windows start before the near bounce. None includes a command
before the far impact, or before the first inward estimate.
[Full credit and public trigger clocks](credit-clock.json)

## A fixed-budget trial of shared early feedback

The earlier fixed/nearest posture hubs (TT56), expected-reply hub
(TT94), four-tick pulses (TT131), settled fold with its own trained
receiver (TT114), predicted-velocity offset (TT172) and observed
post-read motor chunks (TT173) did not justify another posture or replay
sweep. TT121 measured that ordinary recovery is effectively complete
by the far impact.

TT232 tested one previously unissued continuous encoder feedback law.
Two fresh outward fits past y = +0.58 m authorize it without using the
future direction, goal or release ID. This public clock provided
at least 100 ms lead on 65/70 archived far impacts. The shared motor
direction is elbow and wrist pitch. The ratio comes from lane-balanced
medians of 336 actual paid early encoder states on other release IDs.
The centered ready elbow is already at its lower actuator reference
limit, so a mirrored movement would be clipped. The one feasible
finite difference is zero versus the same .22-rad corridor on all
arrivals. The attained position and velocity regulate the references as
the corridor moves. New inward vision, staleness, a valid ordinary
lease, or 20 control ticks returns all authority to ordinary control.
There is no donor waveform or changed late search budget.

All 12 opening launches started with the same exact TT216 72-game
motor bank and settled arm. Optical and search histories and RNG agreed
before changed controls. All six real far contacts and near bounces
matched between branches. Development uses original first-visit
recordings, which may have contributed to that common later bank.
The relevant baseline is the newly executed frozen bank on the exact
same opening, not the earlier active TT216 tape.
[Sealed scope and untouched held docket](protocol.json)

| Release and original difficulty | Stock / early legal and answered | Early lead | Max joint difference at handoff → stock first search |
|---|---:|---:|---:|
| 14540, near-threshold center | 0 / 0 | 296 ms | .196 → .069 rad |
| 7776, low wing | 0 / 0 | 215 ms | .160 → .057 rad |
| 10326, low center | 0 / 0 | 171 ms | .160 → .016 rad |
| 9258, low center | 0 / 0 | 175 ms | .138 → .019 rad |
| 2959, routine left wing | 1 / 1 | 315 ms | .196 → .016 rad |
| 11440, routine right wing | 1 / 1 | 296 ms | .196 → .026 rad |

The change was physical. All six pairs had .108–.187 rad of encoder
separation before far impact. Neither previously untouched weak ball
gained contact. The other two weak balls still failed after real rim
contacts. On 7776, the intervention reduced outgoing longitudinal
speed from +1.50 to +0.17 m/s and still drove the ball downward. On
10326, it moved the contact from 71.5 to 76.0 mm, with no legal payoff.
Both routine wing returns and actual powered answers survived.
All 12,462 sampled native CAD substeps were nonpenetrating.
[Actual actions, causal observations and native referee tapes](development.json.gz)

The zero-to-early-flow reward difference was exactly zero on these
six matched arrivals. The test does not support promoting this
motion or continuing to tune its amplitude. The reserved held openings
and any full course stayed unopened. The result separates two issues:
ordinary credit truly excludes prep, and a generic early displacement
that the ordinary later controller substantially undoes is not enough.
It does not rule out a coupled receiver that keeps and reads early
eligibility and then exploits the different body it actually reached.

Run the Python module `scripts.experimental.tt232_early_flow` from the
repository root with `PYTHONPATH=.:src`, project Python and
`MUJOCO_GL=egl`. The `audit` and `teacher` stages are offline.
The `development` stage resumes only missing matched pairs, and
`held` rejects an unqualified completed development result.
