# TT529: four answered wide repairs, but the velocity-isolation gate fails

A new camera-paced draw-back/return movement changes all four sampled wide
faults into legal, physically answered returns. It also loses one of four paid
controls. The protected center/velocity-isolation gate **fails**: the movement
changes more of the arm than intended. No broader training or fresh full-game
course is admitted under TT529. The separately registered TT533 tests that
whole-arm effect on different actual incoming balls; it does not override this
failed gate or tune the eight development cases.

| Actual development receive | Stock | −.024 m pulse | +.024 m pulse | Following own paid under + |
|---|---:|---:|---:|---:|
| Paid 5728 / 2, lateral | 1 | 1 | 1 | 1 |
| Paid 5237 / 2, compact | 1 | 1 | 0 | absent |
| Paid 4150 / 0, compact | 1 | 1 | 1 | 1 |
| Paid 9806 / 2, lateral | 1 | 1 | 1 | 1 |
| Short 6120 / 2, lateral | 0 | 0 | **1** | 0 |
| Long 3543 / 3, lateral | 0 | **1** | **1** | 1 |
| Long 13630 / 2, lateral | 0 | 0 | **1** | 1 |
| Short 3968 / 2, lateral | 0 | 0 | **1** | 0 |

All target payments in this table are answered by a real opponent return.
Totals are **4 / 5 / 7 of eight**. The positive movement repairs four distinct
incoming balls, including short and long failures, while negative also repairs
3543 and retains all four controls. Positive repairs have **two**, not three,
subsequent paid own returns. Following arrivals can change after the altered
stroke; they are continuation outcomes, not additional same-ball rescues.

## Why this is a different movement

The first archive check ruled out passive recovery as TT527's explanation.
Across **221 later far contacts** from its 48 ordinary games, both roles'
references are exactly the original ready reference. Maximum actual encoder
error is .510 mrad; median maximum joint speed is only 8–48 microradians/s
depending on width/role. The preceding stroke has already dissipated. TT121 and
TT201 reached the same conclusion on earlier controllers. Another home/braking
variant would not address these current failures.

TT529 instead tries to change blade velocity while returning an added reference
displacement toward zero at contact. Let the currently measured encoders give a
blade center and normal through the existing generic RGB/encoder calibration.
The currently observed ball defines its normal gap `g`. The actor advances
monotone progress `s=max(s,clip((.80−g)/.78,0,1))` and asks for the additional
normal translation `a sin(pi s)`, with `a=0,−.024,+.024` meters. This is a
position pulse paced by current observed relative geometry, not a timed path,
constant face sign, or TT475's additive rate-direction blend. A generic local
calibrated Jacobian penalizes extra transverse translation and face rotation.

The ordinary target comes from unchanged TT503. Its internal untilted reference
is accumulated separately as in TT521; all measured camera/encoder history is
actual. The real command always uses the true current reference, original joint
limits and ±.8 signed slew rails. No near simulator, requested landing, hidden
ball/body state, native contact clock, release ID, width assignment, future
trajectory or backpropagation enters the actor. Standard stereo is 30 Hz and
joint control/feedback 60 Hz. Handoff is observed outward `vy>.7`.

These geometric intentions do **not** isolate attained velocity. On positive
paid controls the same-time transverse blade changes are 26.9, 37.3, 13.1 and
2.4 mm; the first two exceed the registered 15 mm limit. Face changes reach
6.49 degrees. Negative also moves one control by 21.4 mm. Actual normal-velocity
changes have mixed signs. The 6120 repair changes normal blade speed by +.854
m/s with only 1.16 degrees normal change, but other repairs have little normal
speed change. The evidence supports a coupled whole-arm capability, not a clean
normal-velocity controller or universally safe stroke.

## Physical evidence and the numerical tail mismatch

All 24 suffixes are physically executed from exact stock prefixes; zero suffix
commands/events match the original ordinary source. The acquisition uses 1,954
shared prefix controls plus 2,791 suffix controls, **4,745 actual controls**,
costing **69.00 CPU / 71.42 wall seconds** on one nice-6 core-1 worker. Every
positive action handoff was actually triggered by observed outward motion;
the evaluator's later paid-stop callback did not time the movement.

The signed-only independent court verifies both sides of all four repairs and
the paid loss. It constructs no near actor or camera. Nine tapes reproduce the
entire event/placement suffix exactly. On positive 3968, the target strike and
legal landing remain exact through the first **35 native events**. The following
opponent contact at 5.47917 s differs at about 1e−14 m in racket center and
1e−5 m/s in outgoing ball velocity; its later table bounce shifts by one native
substep. Both the recorded and independent target are still legal **and
answered**, and both following own returns miss. The independently reissued
tail ends after 405 controls versus 406 recorded, so its full suffix is
explicitly **not bit-exact**. No command is issued after native termination.

`witness-first-divergence.json` retains actual and original events, first
divergence and labels. `signed-witness.json` marks that tape's
`partial_suffix_divergence=True`; it does not claim exact placements there.
All ten verified action prefixes/tails are clear over **30,115 native clearance
samples / 3,768 controls**. Two failed attempts on that last tail add 810 actual
controls before the diagnostic was made target-specific; their complete CPU
totals were not retained. Summed successful branch replay CPU is 41.81 s. The
final resumed worker's 6.99 CPU / 17.62 wall seconds covers only the last proof,
not all prior attempts. Those costs must not be described as a complete witness
campaign total.

The likely extra state is the isolated far forecast/impact solver workspace,
which original `State` retains as an object handle. Before any TT533 native
fork, its runner additionally snapshots/restores those complete MjData objects
and scoped opponent runtime tables. All twelve TT533 independent gain/loss
replays then match their entire histories exactly. This fixes fork fidelity
for the new study without rewriting the historical TT529 receipt.

`protocol.json` pins the original gate, actor, source tapes and case selection.
Cases were selected from actual ordinary stock outcomes and public reachability,
not positive-pulse outcomes. They are development, not new held games.

```sh
python -m scripts.experimental.tt529_pulse_course seal
python -m scripts.experimental.tt529_pulse_course native
python -m scripts.experimental.tt529_native_witness
```

No shared controller, camera, hardware, opponent, motor bank or handoff file
was edited. TT533 is a separate, explicitly coupled-movement protocol.
