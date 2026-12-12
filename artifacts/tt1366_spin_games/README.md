# TT1366 · Reactive spin in 12 historical games

**Sidespin changed more between replies. Topspin changed less.** The
opponent answered all 25 earned shots. Eighteen replies changed at least
two of placement, height, pace, angle and bounce depth. One consecutive
sidespin reversal survived the table bounce with both magnitudes above
10 rad/s. No reply retained 20 rad/s of backspin. The unchanged
[TT1355 criteria](protocol.json) therefore passed four of five checks.

| Measured result | TT1355 | TT1366 |
|---|---:|---:|
| Partner answers | 29/29 | 25/25 |
| Arm returns on openings | 12/12 | 12/12 |
| Arm returns on later shots | 17/29 | 13/25 |
| Median complete streak | 2.5 | 2 |
| Two or more large changes | 18/29 | 18/25 |
| Repeated large changes, legal arm returns / seen | 2/8 | 2/7 |
| Opposite wings, legal arm returns / seen | 8/12 | 5/9 |
| Fast and deep, legal arm returns / seen | 2/5 | 2/6 |
| High contacts at z ≥ 1.25 m, legal / seen | 1/3 | 2/2 |
| Outer contacts at absolute x ≥ 0.40 m, legal / seen | 7/7 | 4/5 |
| Median longitudinal speed at y = −1.10 m | 3.64 m/s | 3.76 m/s |
| Median time between arm contacts | 1.61 s | 1.64 s |
| Median bounce-to-touch time | 227 ms | 217 ms |
| Ordinary stock fallback | 3 | 2 |

The [TT1365 partner](../../scripts/experimental/tt1365_reactive_spin.py)
keeps TT1285's position and pace draws. It uses the last actual racket
and table departure spin in the same point to favor a direction change.
A seeded draw permits repeated directions and preserves most rare high
requests for the original search. Placement, pace and spin all
contribute to the choice among physical brush strokes. The separate
post-bounce forecast uses the native arrival solver after a guarded
flight and timed blade check. Spin always comes from contact.

The [games](../../scripts/experimental/tt1366_spin_games.py) carried the
same TT994 prior player from the same starting memory across the same
12 historical assignments. First earned arrivals matched on the shot,
request, ball state, carriage and request time in all 12 starts. The arm
returned 9 of those first replies under TT1355 and 8 under TT1366.
Later flights depend on both players. The controller had only its
ordinary public inputs and never received the partner's request.

Median absolute lateral, height and pace errors at requested depth were
1.30 cm, 2.29 cm and 0.325 m/s, versus 2.35 cm, 2.30 cm and 0.323 m/s
for TT1355. Three replies in each run lacked that pre-impact crossing.
Each of the four untouched TT1366 replies crossed a timed blade patch.
Of the three untouched TT1355 replies, launch 2871 leg 2 lacked a
verified crossing despite its preview. No recorded delivery ended at a blocked
landing in either run.

[TT1367](../tt1367_spin_audit/README.md) reports both spin components
and actual fallbacks. [TT1368](../tt1368_backspin_probe/README.md)
tests the remaining backspin gap separately. The inherited
[TT1186 comparison](comparison.json) concerns placement diversity only.
These developmental samples do not establish general reliability.

Independent [native replay](switch.json) matched 3,899 commands, 70
paddle contacts, all placements, events and terminal faults. From the
project root with one CPU worker and one BLAS thread, the original
creation sequence was

```sh
python -m scripts.experimental.tt1366_spin_games design
python -m scripts.experimental.tt1366_spin_games run 3
python -m scripts.experimental.tt1366_spin_games report
python -m scripts.experimental.tt1366_spin_games witness
python -m scripts.experimental.tt1367_spin_audit
python -m scripts.experimental.tt1368_backspin_probe
```

The design command expects a new plan path. Check existing receipts with
`python -m pytest -q tests/test_tt1365_reactive_spin.py`.

[Scores and changes](summary.json) · [Game manifest](prior.json)
