# Training screen stopped at calibration

[Protocol](protocol.json) · [History length](history.json) · [Labels](summary.json) · [Source](../../scripts/experimental/tt946_shared_drive.py) · [Runner](../../scripts/experimental/tt946_history.py)

The proposed experiment would fit one shared ten-parameter change to five feedback drives across 29 right shots, penalizing newly lost wins. Before fitting, verify the rehearsal labels against live play. Reconstruct the public camera, encoder and reference history at +7 using all 21 earlier records. The first attempt stopped before grading because the older initializer expected 24 earlier records. The runner sets the available length explicitly. This is an offline test of the training environment. The baseline drive reconstruction depends on the recorded trajectory.

The nominal grader recognized all thirteen failures but only ten of sixteen wins. Agreement of 23/29 (79.3%) missed the required 80%. No policy was fitted. No transfer shots were scored. Run `python -m scripts.experimental.tt946_history run`.
