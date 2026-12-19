# CL598 · Carry stronger steering into new camera combinations

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/side_transfer.py) · [Verifier](../../scripts/continual/side_transfer_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drift_echo.py)

Each run restored table experience only. A registered moving gripper camera and an external camera deliver staggered observations at 30 Hz each. No explicit placement, height, prescribed outgoing velocity or suppression of the initial approach. The controller still uses a starting posture, static survey, gravity projection, forecast clock and an engineered choice to increase lateral feedback after the first encounter. The fixed half-strength term is a design decision informed by previous simulated drops.

| Qualifying flights | High A | High B | Shifted A | Shifted B | Total |
|---|---:|---:|---:|---:|---:|
| Updating | 11 | 10 | 7 | 14 | 42 |
| Same response frozen | 9 | 10 | 7 | 8 | 34 |
| Same response empty joint inverse | 6 | 4 | 4 | 8 | 22 |
| CL591 updating | 8 | 9 | 6 | 14 | 37 |
| Stationary | 2 | 2 | 2 | 2 | 8 |

The joint memory advantage vs empty survived all four drops. Online updates helped twice, with a two-flight advantage remaining after removing the best result. First action differences vs frozen occurred at ticks 38, 102, never and 144. Durations with updating were 4.93, 4.07, 3.35 and 6.00 seconds. On shifted A the extra steering gained a flight but lost .73 s vs the original. Six seconds is a censoring limit. This comparison does not establish superiority over fixed effort or targeted motion under the same stronger feedback.

All first motion proposals were at tick 10. Against stationary the first rig A had only one eligible pre-impact encoder sample and no detectable two-count change. The remaining three showed 39.6, 31.3 and 39.6 ms lead. [CL599](../cl599_update_transfer/README.md) tests replication. [CL600](../cl600_side_rehearsal/README.md) tests disconnected timing.

Use CL524 settings and run `python -m scripts.continual.native_batch side_transfer 0 1 2 3`, then `python -m scripts.continual.side_transfer_score`. Primary implemented and verified this study. Reported CPU seconds were 584.19.
