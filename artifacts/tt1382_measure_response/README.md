# Better motor forecasts left legal returns unchanged

The [TT1380 fit](../tt1380_motor_history/README.md) substituted into the existing contact readout changed motor commands on **22 of 55** approaches. Both variants earned the same 24 legal returns. No changes in either direction.

The [aligned comparison](../../scripts/experimental/tt1382_measure_response.py) uses archived camera and encoder packets through decision +10. It checks that the pre-decision simulated encoders and references match. Commands are equal before the substitution. The isolated evaluator feeds back the resulting body after +10. This resolves the truncated trace in [TT1381](../tt1381_motor_readout/README.md).

On 51 distinct eligible contacts, predicting forward from +10 under the incumbent drive cut center error from 6.75 to 5.62 mm and velocity error from 0.170 to 0.134 m/s RMS. Timing error stayed near 0.30 controls. Departure velocity error barely moved from 2.402 to 2.394 m/s. [TT1384](../tt1384_edge_residual/README.md) localizes most of that error to impacts near the edge. Stop the substitution as a standalone intervention.

[Protocol](protocol.json) · [Measurements](summary.json)
