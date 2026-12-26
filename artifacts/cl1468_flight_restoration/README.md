# CL1468 · Does new timing restore the second strike?

[Protocol](PROTOCOL.md) · [Branches](../../scripts/continual/flight_restoration.py) · [Tests](../../tests/test_flight_restoration.py) · [Results](results.json)

**Yes, partly.** With a 100 ms head start, [CL1463](../cl1463_lead_cost/README.md) found zero powered second hits after the full opening lift. Letting a teacher choose the next reversal recovered 17 on livelier and nine on lower rebound out of 32 each. No recovery in the menu powered the second on both signs of initial x spin on any of those lifts. The ordinary opening retains more opportunities.

| Livelier / lower rebound | Old continuation | Best single new setting | Any option per release | Three adjacent delays work | Any shared across opposite x spins |
|---|---:|---:|---:|---:|---:|
| Original opening | 20 / 17 | 21 / 19 | 21 / 21 | 21 / 14 | 7 / 8 |
| Early full lift | 0 / 0 | 16 / 9 | 17 / 9 | 8 / 2 | 0 / 0 |
| Early full dip | 19 / 12 | 19 / 13 | 19 / 13 | 18 / 11 | 11 / 8 |

Keep the same first collision on every recovery and verify its speed, time, radius and height. The teacher begins at the first complete read following both the true contact and two original active writes, choosing either the old continuation or one of 28 bounded pitch alternatives. The adjacent-delay test uses a single magnitude and requires success at all three neighboring delays. The opposite spin column allows a different choice per release but requires the same choice across signs. A controller using new observations after the bounce could select different actions for the two signs. No branch authorizes earlier movement or uses an online learner to choose these delays.

Among the 26 openings per panel at or above 121 mm/s, 14 / 9 recovered power and 6 / 2 tolerated adjacent timings. On all 32 early lifts, even removing initial x spin allowed only 17 / 7 powered seconds vs 31 / 24 with the original opening and the same recovery menu. Compared to keeping both the original opening and continuation, selecting after the early lift gained 6 / 1 wins and displaced 9 / 9. No case for replacing the current start. A better comparison would train for the joint effect of contact and recovery under the new actuator delays.

Run `python -m scripts.continual.flight_restoration`. CPU 7.42 s.
