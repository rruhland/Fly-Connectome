# Can the arm tell a deflection from a depth mistake?

At cue +10, forecast a single issued movement. Estimate the probabilities of success, edge deflection, short and long from radius, signed height, absolute width, flight range and two departure velocity components. Maintain counts, sums and sums of squares by class. Supply prior means and variances informed by earlier diagnostics. Each award teaches the learner after prediction. Use a public outbound camera reading and gravity projection to label faults. Skip unobservable faults.

All 2,571 historical ordinary movements from TT788 and the combined TT792 run are in chronological roster order. The table covers TT783 and TT786 after TT775. The 43 real faults include 24 classified as edge, ten short and nine long by post hoc diagnostics. The edge category includes complete misses and deflections. The withheld diagnostic label uses native departure and end reason. Neither is a learner input.

| Memory | Fault log loss ↓ | In highest-risk 5% | Correct direction among them |
|---|---:|---:|---:|
| Unchanged prior | .0574 | 29 | 27 |
| Reset | .0584 | 29 | 27 |
| Successes | .0778 | 28 | 27 |
| Mistakes | .1202 | 29 | 24 |
| Locked | .0634 | 30 | 25 |
| Carry | .0634 | 30 | 25 |

**Stop.** Missing outgoing readings censored 21 of the 43 mistakes. The carried learner improved over the one-sided updates, but the initial estimate chose better directions. Historical sampling cost 10.92 CPU seconds. No action changed.

[Protocol](protocol.json) · [Summary](summary.json) · [Pre-update forecasts](rows.json.gz) · [Code](../../scripts/experimental/tt801_flight_classes.py). Run `python -m scripts.experimental.tt801_flight_classes run`.
