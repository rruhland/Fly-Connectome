# TT236 — Keep the attained prep through the observation gap

**The ordinary handoff commanded the early movement back toward home
before a consistent incoming track existed. Removing that reversal
preserved the body change, but did not rescue any of four weak balls.**
Both routine openings remained true legally scored and powered-answered
returns. No gain sweep or fuller course opened.

## What actually backs the arm away

The six TT232 pairs reached a signed joint-mode difference of +.153–.217 rad
at the original early-to-ordinary handoff. Only −.030 to +.021 rad remained
when two distinct, fresh, compatible inbound fits had arrived. The unmodified
control handed off 4–6 ticks before those fits, with the first ordinary
search another 12–21 ticks later. The component of the applied rate
projected along the common prep direction was negative on
17 of the 34 intervening controls:

| Exact ordinary command source | Negative-direction controls |
|---|---:|
| No inward observation, home fallback | 4 |
| Partial-confidence field blended with home | 6 |
| Full-confidence field request | 7 |
| Temporal correction or an active MPC lease | 0 |

The field’s confidence measures nearby archived feature support, not
agreement between camera velocity fits. It can count as full-confidence
while its chosen reference still erases preparation on an uncertain
incoming flight. This narrows the source of the reversal to actual desired
and issued controls. It does not imply the ordinary braking was dynamically
unnecessary. The physical comparison below tests that consequence.
[Exact source classification and command/encoder evidence](source-handoff.json)

## The intervention retains references, not a new rest pose

Replay the stock TT232 early controller unchanged up to its actual public
handoff. Until the first two compatible inward fits, subtract **only**
the negative projection of the ordinary desired increment onto the early
movement’s direction, relative to the currently issued reference.
The remainder of the reference, slew/torque limits, ordinary optics,
history, plan budget, and learned bank are unchanged. There is no extra
accelerating instruction or absolute posture target. A normal plan lease,
an observed crossing into the receiving half, or eight ticks stops the
bridge immediately if the agreement clock has not already done so.
All six actual bridges ended on the agreement clock, with 2–6 changed controls.

This differs from TT201's earlier own-outbound-phase selection of an encoder
stopping endpoint. TT236 alters no stop target and keeps the exact same
movement through the transition to unreliable inbound feedback. Native
far impact, near bounce and receive-line records are all identical in the
three conditions. Neither exact arrival nor the native opponent draw enters
the actor. The newly issued public history, RNG and all commands through the
start of the handoff match the earlier TT232 early controller. The archived
TT232 stock and early controls are shared, not rerecorded.
[Sealed intervention and complete roster](protocol.json)

| Source opening | Stock / early / bridged, own legal and powered answered | Added encoder difference at agreement → stock search |
|---|---:|---:|
| 14540, near-threshold center | 0 / 0 / 0 | .169 → .046 rad |
| 7776, low wing | 0 / 0 / 0 | .100 → .059 rad |
| 10326, low center | 0 / 0 / 0 | .118 → .120 rad |
| 9258, low center | 0 / 0 / 0 | .112 → .044 rad |
| 2959, routine left | 1 / 1 / 1 | .149 → .044 rad |
| 11440, routine right | 1 / 1 / 1 | .172 → .035 rad |

The interventional differences above compare the bridged arm to the already
moving **unbridged** arm, not to stock. The two untouched weak arrivals still
had no blade hit. Bridge on 7776 had a 75.2 mm contact and continued downward
into a fixture. On 10326 the bridge changed the outgoing ball from the
unbridged +1.27 m/s longitudinal, +4.31 m/s vertical to +4.10 and +1.63 m/s.
It failed on the near half. The two routine arrivals still landed legally
and drew actual far replies. All 5,917 new CAD substeps were nonpenetrating.
[Exact new native actions, perception and outcomes](bridge.json.gz)

The observation-gap bridge thus fixed the identified motor discontinuity
without fixing returnability. TT228's interior teacher coordinated the
actual early motion with its later wrist, pan and blade impulse rather
than handing a generic elbow/pitch offset to the old late motor law.
This screen supports neither further bridge tuning nor an early hold as
a substitute for that coupling.

Run `python -m scripts.experimental.tt236_bumpless_handoff audit` and
`seal` offline with `PYTHONPATH=.:src`. Stage `run` uses project Python
and EGL for exact native comparisons. It resumes missing pairs and refuses
to rerun a completed receipt. The TT232 and TT236 unit tests pass.
