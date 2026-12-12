# TT1367 · Which spin changes survived the bounce?

[TT1366](../tt1366_spin_games/README.md) reached five racket departures
above 20 rad/s in absolute sidespin, up from three under TT1355. Only
one stayed above that threshold after the bounce. The larger median
sidespin change came with a smaller median topspin change.

| Earned shots only | TT1355 | TT1366 |
|---|---:|---:|
| Shots / consecutive pairs in a point | 29 / 17 | 25 / 13 |
| Median total spin at racket release | 26.3 | 24.8 |
| Median total spin after table bounce | 26.2 | 25.5 |
| Median change of signed sidespin, racket / table | 9.1 / 8.6 | 15.0 / 13.9 |
| Median change of signed topspin, racket / table | 18.4 / 18.9 | 13.7 / 10.7 |
| Absolute sidespin ≥20, racket / table | 3 / 3 | 5 / 1 |
| Backspin ≥20, racket / table | 9 / 0 | 7 / 0 |
| Topspin ≥20, racket / table | 3 / 13 | 1 / 10 |
| Sidespin reversals ≥10, racket / table | 0 / 0 | 1 / 1 |
| Topspin reversals ≥10, racket / table | 3 / 1 | 1 / 0 |
| Reversals on either axis ≥20, racket / table | 1 / 0 | 0 / 0 |

Spin is in rad/s using [TT1315's axes](../tt1315_spin_audit/README.md).
Changes are absolute differences of signed components between consecutive
earned partner replies in one point. A reversal requires both magnitudes
to meet the cutoff and their signs to differ. On launch 15284, legs
1 and 2, sidespin changed from +12.5 to −13.1 at racket departure
and +11.1 to −12.1 after the bounce. The arm returned both.

The 19 brush requests comprised nine positive and four negative side
brushes, four top and two back. All 19 used a verified directional
stroke, and the arm returned eight of them. Six requests used the
original planner, including both stock fallbacks. The arm returned
five of those six. The choice probabilities varied with the shot
height request and previous spin, so this comparison cannot isolate a spin effect on returns.

**Recommendation** — Retain reactive sidespin as an optional practice
condition. Keep measuring signed changes after the bounce and reserve
occasional slower shots for [stronger backspin](../tt1368_backspin_probe/README.md).
The matched control results and the original TT1355 spin gate remain
in the [full audit](summary.json).

[Measurement code](../../scripts/experimental/tt1367_spin_audit.py) · [Tests](../../tests/test_tt1365_reactive_spin.py)
