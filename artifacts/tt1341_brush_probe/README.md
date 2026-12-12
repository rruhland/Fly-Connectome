# TT1341 · Can the far paddle change spin?

**Yes, within a limited range.** On seven of eight identical incoming
balls, opposite side-brush requests produced opposite signs of sidespin.
The median difference was 39.2 rad/s at racket release and 36.0 rad/s
after the table bounce. Only one pair reached 20 rad/s in both directions
at racket release. These are alternative responses to the same ball.
They do not measure consecutive changes in a rally.

[TT1340](../../scripts/experimental/tt1340_brush_partner.py) samples a
larger sideways or vertical blade velocity within the existing 3.45 m/s
carriage limit. It adjusts the face angle, scores spin along the requested
axis alongside placement and pace, and requires a native approach, legal
bounce and timed support under the TT1220 clamp guard. The paddle imparts
spin through physical contact. The controller never writes spin to the
live ball.

## Matched departures

The [probe](../../scripts/experimental/tt1341_brush_probe.py) reissued
the first eight eligible TT1181 historical TT957 openings and arm commands
through the earned legal return. Each branch used the same TT1180 placement
and pace request on the same incoming ball. The control reproduced the
TT1226 guarded TT1180 arrival. After the award the arm held its reference.
These eight development cases compare physical supply only.

| Request | Racket topspin | Racket sidespin | Post-bounce topspin | Post-bounce sidespin | Requested sign at racket | Requested component ≥20 at racket |
|---|---:|---:|---:|---:|---:|---:|
| TT1180 control | −17.1 | +5.8 | +10.2 | +5.4 | — | — |
| Top | +5.3 | +5.7 | +36.5 | +5.3 | 7/8 | 1/8 |
| Back | −40.4 | +4.0 | −7.8 | +3.7 | 8/8 | 7/8 |
| Side + | −18.0 | +14.0 | +11.7 | +12.7 | 8/8 | 3/8 |
| Side − | −18.4 | −16.8 | +12.2 | −15.5 | 7/8 | 4/8 |

Spin columns show signed medians in rad/s using [TT1315's axes](../tt1315_spin_audit/README.md).
Top and back requests achieved a median paired separation of 51.3 rad/s
at release and 46.4 after the bounce. The requested signs held on both
branches for seven of eight pairs at release and six after the bounce.
For sidespin, seven pairs retained both signs after the bounce and none
retained 20 rad/s on both branches.

All 32 requested replies landed legally. Twenty-nine crossed an
independently timed blade position and the other three touched the held
paddle. These numbers include five stock fallbacks. All eight control
replies crossed a timed position. A prior timed position is evidence of
reach, with recovery from the current stroke still untested.

| Request | Brush used | Median absolute lateral error | Median absolute height error | Median absolute pace error | TT1185 multiple changes |
|---|---:|---:|---:|---:|---:|
| Control | — | 3.8 cm | 3.5 cm | 0.31 m/s | 4/8 |
| Top | 7/8 | 3.1 cm | 4.0 cm | 0.37 m/s | 2/8 |
| Back | 7/8 | 3.5 cm | 5.7 cm | 0.66 m/s | 4/8 |
| Side + | 6/8 | 2.8 cm | 1.7 cm | 0.33 m/s | 3/8 |
| Side − | 7/8 | 3.5 cm | 3.0 cm | 0.41 m/s | 3/8 |

Errors compare measured values with the request at its own depth.
Changes compare each reply with its opening under TT1185. The matched
requests yielded different physical placements and speeds, so these
results cannot isolate the causal effect of spin on learner outcomes.

## What did the wider blade motion add?

[TT1342](../../scripts/experimental/tt1342_brush_score.py) kept the signed
score and search budget and restored ordinary TT1180 blade proposals on
the first four matched prefixes. All 16 extra flights were legal and
crossed timed positions. The median top/back gap at separation was
26.5 rad/s with ordinary motions and 51.3 with wider brushing. The
sidespin gap was 7.7 versus 39.2 rad/s. For each axis the requested
signs were both achieved on two of four pairs with ordinary motions and
four of four with the wider brush. [Score comparison](../tt1342_brush_score/summary.json)

**Recommendation** — Mix occasional side-brush and backspin requests
into varied practice. Track signed spin after the table bounce alongside
pace, placement, reply rate and consecutive changes. Strong backspin
at departure rarely persisted to the arm, and pace error rose for that
request. This pilot supports a live test of spin diversity. It establishes
neither a return-rate benefit nor human-level spin.

Run `python -m scripts.experimental.tt1341_brush_probe` and then
`python -m scripts.experimental.tt1342_brush_score` from the repository
root with one CPU worker and one BLAS thread.

[Summary](summary.json) · [Matched physical events and hashes](matched.json.gz) · [Score-only events](../tt1342_brush_score/score.json.gz)
