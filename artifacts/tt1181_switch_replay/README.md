# TT1181 · First earned reply against the switching partner

The [TT1180 partner](../../scripts/experimental/tt1180_switch_partner.py)
answered **46 of 46** recorded legal first arm returns. The archived TT817
opponent answered 45. On 33 replies, TT1180 changed at least two measured
characteristics from the preceding delivery. TT817 did so on 19.

| Observed change between consecutive shots | TT817 | TT1180 |
|---|---:|---:|
| Legal second deliveries | 45 | 46 |
| Both line measurements available | 45 | 44 |
| At least two large changes | 19 | 33 |
| Crossed between opposite wings | 7 | 15 |
| Median absolute lateral change | 16.3 cm | 28.4 cm |
| Median absolute height change | 4.9 cm | 8.4 cm |
| Median absolute incoming pace change | 0.31 m/s | 0.76 m/s |
| Median absolute horizontal angle change | 9.2° | 12.1° |
| Median absolute bounce depth change | 14.1 cm | 22.4 cm |
| Median interval between far contacts | 1.640 s | 1.628 s |

[TT1185](../../scripts/experimental/tt1185_switch_audit.py) measures speed,
height, direction and lateral position at y = −1.10 m and depth at the bounce.
Two TT1180 balls bounced beyond the line. Their deliveries remain in the
denominator and their changes are unknown. The intervals include the same
opening flight and the historical arm swing in both conditions.

## What the partner actually supplied

The far player observes its previous shot and the current incoming ball.
A seeded continuous draw changes the chances of both an opposite-side
counter and a change of pace. Placement, pace, height and depth remain
variable. For each return the far paddle considers different physical
interception times, face angles, speed and brush. An approximate flight
score orders candidates. Selection requires a native contact preview, a
legal first bounce and a timed crossing of an independently attained
blade patch. The live referee alone scores actual contacts and landings.

The new search supplied 41 shots. Five needed the existing ordinary
fallback. At the requested depth, median absolute errors against the first
request including fallback were **2.0 cm lateral, 3.7 cm vertical and
0.15 m/s in forward pace**. The respective 90th percentiles were 16.3 cm,
22.6 cm and 0.93 m/s. The original request and a successful search do not
guarantee a high ball or a precise target. All 46 reached their requested
depth. The actual post-bounce path crossed a timed patch in 45 cases.
The remaining ball physically contacted the held arm first.

## Scope and reproduction

Use every point with a first paid arm return in all 24 TT957 early and
24 TT969 prior starts. Replay the original commands through that award.
Verify the physical events, observed ball, spin, velocity, carriage and
opening before accepting the pair. Hold the existing arm reference after
the award and follow the next native reply only. No second arm score is
claimed. These historical starts include development examples. A timed
patch shows reach from a recorded pose sequence starting at ready.
It cannot guarantee recovery from the live arm's preceding motion.

Use `python -m scripts.experimental.tt1181_switch_replay` on one worker.
For live use, enter `tt1180_switch_partner.enabled(arena)` inside the
TT994 course and retain TT478 footwork. The independent
[TT1182 variant](../../scripts/experimental/tt1182_early_partner.py)
prefers an earlier contact and a deeper fast reply. Both leave the
measured opening and learner interfaces unchanged.

[Inputs and cases](protocol.json) · [Measured replies](replies.json.gz) ·
[Summary](summary.json) · [Replay code](../../scripts/experimental/tt1181_switch_replay.py)
