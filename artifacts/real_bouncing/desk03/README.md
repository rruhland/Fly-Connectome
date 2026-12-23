# Desk 03 · Will the ball come back onto the blade?

**Keep the current motor for now.** Expressing the learned face normal
relative to the drop pose helped on a responsive simulated arm and hurt
on two slower profiles. No first contact had a rising blade in the
profile closest to the recorded elbow and wrist response. Motor learning
tied frozen on 12–20 cm rises. No new physical tests.

## Check against the desk

The strongest saved physical attempt had ten active exchanges over
299 ms. The shoulder and elbow each spanned 0° at the encoder, the
wrist flex 2.02°. The elbow goal spanned 7.03°. Replaying those issued
changes open loop about the initial loaded position gives these mean
absolute errors on the nine subsequent observations, in degrees.

| Response assumption | Shoulder | Elbow | Wrist flex |
| --- | ---: | ---: | ---: |
| Bright | 0.668 | 2.891 | 1.403 |
| Room | 0.428 | 2.059 | 0.759 |
| Slow | 0 | 0 | 0.274 |
| Shift | 0.243 | 0.739 | 0.235 |

Use `trace_error(record)` in [plate_score](../../../scripts/bouncing/plate_score.py)
with a local numeric drop record. Each drive sees the same reference
changes. The first pose supplies a constant load offset. The slow case
uses two stalled axes by construction. This is a plausibility check
against the same short trace that motivated that scenario. It does
not establish the torque, true latency or cause of the low response.

## Paired test

Run `python -m scripts.bouncing.plate_score` with the sibling Sandbox
fake fixture. No serial access. This writes per-event and paired results
under `runs/desk/plate.json`. Development used 93200–93207 on each body.
The following 64 new drops were paired across nine policies. Each
condition got 16 different seeds starting at 93500, 93516, 93532 and
93548 in order. Only carry kept motor statistics across those drops,
including the three body changes. No outcome was fed to the learner.

The 300 Hz evaluator varies release position, gravity, drag, spin, grip,
friction and restitution. It uses a local perturbation of the arm's
translation Jacobian, a separate pitch and roll model and a circular
76 mm radius blade. A normal impulse with bounded tangential friction
changes both spin and velocity. The drive delays, accelerates and brakes
toward rounded targets with a dead band. Sensors have separate shutter
phases, skew, jitter, delay, losses, encoder noise and quantization.
The controller receives the same desk marks and joint exchanges as in
Ready. Only the evaluator sees contacts. This is a local dynamics model
with synthetic marks, no pixel detector, shaft compliance, occluding
hands, rim collisions, support removal or return phase. For image
evidence see [Desk 02](../desk02/README.md).

Level rotates the estimated normal and its derivatives so the initial
pose is horizontal. Translation and physical grip stay unchanged.
All desk variants use the existing release cue, timing shift and action
limits. CL694 uses its original unshifted motor. Cold starts without
table motor coefficients. Frozen still updates its optical state.

| Motor | Rising at first contact | Second contact | Third contact | Two assisted rises | 12–20 cm rises |
| --- | ---: | ---: | ---: | ---: | ---: |
| Passive | 0 | 64 | 56 | 0 | 12 |
| CL694 | 5 | 63 | 48 | 0 | 12 |
| Desk cold | 0 | 63 | 39 | 0 | 11 |
| Desk frozen | 31 | 49 | 39 | 9 | 16 |
| Desk online | 31 | 49 | 39 | 9 | 16 |
| Level cold | 21 | 63 | 56 | 4 | 18 |
| Level frozen | 26 | 57 | 44 | 11 | 28 |
| Level online | 26 | 57 | 44 | 11 | 28 |
| Level carry | 27 | 60 | 42 | 11 | 27 |

First through third contacts and assisted pairs count drops. The last
column counts individual flights, including passive rebounds and
coasting after optical expiry. Assisted means the controller was active,
local surface velocity exceeded 1 cm/s upward and the ball rose at least
45 mm. Two such events in a drop need not be consecutive. None of these
proxies establishes a causal benefit without comparison to hold.

| Profile | Release detections | First command after release, median | Desk / level assisted pairs | Desk / level 12–20 cm rises |
| --- | ---: | ---: | ---: | ---: |
| Bright 30 Hz | 16 | 100 ms | 0 / 9 | 0 / 16 |
| Room 20 Hz | 16 | 150 ms | 5 / 2 | 9 / 7 |
| Slow 30 Hz | 16 | 100 ms | 1 / 0 | 3 / 3 |
| Shift 20 Hz | 14 | 167 ms | 3 / 0 | 4 / 2 |

No early releases. First command means an issued change over 0.15°
on any axis among moving runs. Level gained band flights on 12 drops
and lost on five against Desk, net +12 (+10 without the largest gain).
Against level cold it gained on 11 and lost on five. Carry gained on
five and lost on six against a fresh level start. The gain is concentrated
in the fastest drive. The slow case moved upward during 36 later contacts
with level, often after the ball was already too low. Do not infer
sustained play from raw contact counts or promote the correction globally.
