# Learn optical depth inside the rim alert

Keep ordinary TT788 movements with predicted radius below 70 mm. A gravity estimate using predicted height and forward location at impact plus a first-order range reduction supplies the initial depth. Fit a residual toward TT762's later optical landing estimate with regularized least squares. On failure, make a signed guess from the forecast about which end of the depth interval was violated. Move the target outside that end and use weight three. This heuristic can assign a wrong cause. The actual native cause is held for diagnosis.

The first block supplies earlier experience. On TT783 and TT786, 1,514 of 1,806 movements had a visible target. Among 18 failures, eight were diagnosed as short, nine long and one a deflection. Historical range and error types had been inspected.

| Estimator | Mean visible error, cm | Correctly directed faults among 36 highest risks | Correct outside 0.23 to 1.31 m |
|---|---:|---:|---:|
| Simple range | 17.1 | 5 | 6/50 |
| Impact and drag | 13.8 | 6 | 6/37 |
| Reset | 14.3 | 5 | 5/40 |
| Successes | 13.4 | 5 | 5/25 |
| Mistakes | 18.7 | 3 | 12/240 |
| Locked | 13.4 | 6 | 6/35 |
| Carry | 13.4 | 6 | 6/37 |

**Stop before an intervention.** Carry did not improve the number of detected faults over the geometric estimate. Only one of eight actual short faults was flagged in the right direction by carry at the fixed threshold. Historical readout took 9.57 CPU seconds.

[Protocol](protocol.json) · [Summary](summary.json) · [Predictions](rows.json.gz) · [Code](../../scripts/experimental/tt808_flight_margin.py). Run `python -m scripts.experimental.tt808_flight_margin run`.
