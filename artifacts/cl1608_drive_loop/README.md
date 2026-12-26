# CL1608 · Limiting motion before vision expires

[Protocol](PROTOCOL.md) · [Simulator](../../scripts/continual/drive_loop.cpp) · [Study](../../scripts/continual/drive_loop.py) · [Results](results.json.gz) · [Tests](../../tests/test_drive_loop.py)

**The four-count cap removed every abrupt transition into a hold in this replay and preserved every score for each of the three disturbance signs.** Begin a separate active-camera test of this constraint on the earlier player. The unrestricted CL1600 policy itself remains a development candidate.

The new batch runner updates a recursive least squares model on its own issued commands and the quantized position changes at 30 Hz. It carries the posterior through each chronological history, clearing the lag buffer on activation. The actuator receives the resulting tape and produces the next readings. The independent Python actuator agreed on every measured pitch angle. On both development panels all original online model readouts, measured counts, requested changes and powered scores matched [CL1601](../cl1601_recurrent_drive/README.md) for all signs. Camera and other-axis histories, preparation and activation remain recorded. A successful sequence starts at contact two, requires upward paddle speed above 50 mm/s and ball rise at least 45 mm. The contact must precede expiry. The rise can finish afterward.

If the latest accepted sample is older than 120 ms less one exchange, an absent next image would force a hold. Limit pitch steps to four counts from that observation. Stronger braking instead reduces the rate toward zero by up to four counts whenever the sample is over two periods old. Both respect the original limits. Grade absolute final rate above four counts, rapid measured turns, and all-joint travel for 500 ms after expiry. Floor sums the per-offer minimum score across signs. The development laws replay the same 24 starts with 22 activations each.

| Panel | Action | Hits / pairs / floor | Abrupt holds | Rapid turns | Median / peak travel ° |
|---|---|---:|---:|---:|---:|
| 56 practice | Free | 62 / 14 / 54 | 14 | 24 | .248 / 2.615 |
| | Cap | 62 / 14 / 54 | 0 | 22 | .248 / 2.359 |
| | Brake | 61 / 14 / 53 | 0 | 21 | .146 / 2.366 |
| Constant | Free | 20 / 1 / 17 | 2 | 6 | .116 / 2.876 |
| | Cap | 20 / 1 / 17 | 0 | 6 | .116 / 2.419 |
| | Brake | 19 / 1 / 16 | 0 | 6 | .042 / 1.270 |
| Combined | Free | 24 / 7 / 21 | 3 | 4 | .186 / 2.925 |
| | Cap | 24 / 7 / 21 | 0 | 4 | .186 / 2.561 |
| | Brake | 23 / 7 / 20 | 0 | 4 | .118 / 1.507 |

The cap changed seven development histories. On 155531 constant and 155530 combined it changed earlier writes through retained estimates, despite no early age warnings. Earlier warnings occurred only on practice offers 151910 and 151914. Stronger braking lost 155513 constant and 155510 combined. Their first altered commands were on sample ages 77.3 and 75.3 ms. On 150211 practice it changed the motion even before the first warning because memory had changed. A final limit alone cannot establish smoothness through the stroke or a safe physical stop.

Run `python -m scripts.continual.drive_loop` with output absent and a C++17 compiler. Recorded CPU 8.10 seconds. Use [CL1612](../cl1612_feedback_practice/README.md)'s Python controls when a policy consumes residuals. The low-level snapshot and latest switches in this runner only hold the early response feature. [CL1613](../cl1613_camera_brake/README.md) tests the cap with new images.
