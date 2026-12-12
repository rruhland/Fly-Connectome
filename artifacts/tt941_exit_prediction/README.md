# Can the player see a wide exit coming?

[Plan](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt941_exit_prediction.py)

Recreate all twenty exactly matched lateral TT936 cues. Verify each factual command through +10. At +7 and +10 use only the current movement drive, camera estimate, encoder history and current reference to forecast the ball departure. Project lateral and depth travel using the same horizontal range factor. The combined outside, long or backward warning identified four of six faults at +7 and five at +10. Both flagged six of fourteen legal shots, beyond the two allowed. Reject the combined warning.

For the eleven right shots alone, projected x above 0.7625 m at +7 flagged all three actual sideline misses, no legal returns and missed the backward shot. This subgroup was selected after seeing the data. See [TT942](../tt942_right_signal/README.md) for application to other courses.

Run `python -m scripts.experimental.tt941_exit_prediction run`.
