# CL992 · A familiar camera view can hide a changed grip

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/slip_history.py) · [Independent replay](../../scripts/continual/slip_history_score.py) · [Results](results.json)

**New flight measurements rescued 12 of 24 follow-up drops, with no displaced pairs in that subset.** Both learners struggled on the first drop after the camera and blade turned together. The updating learner also missed an extra release on 99283, failing the permission screen. Keep this as evidence of learning in a designed simulation.

Use four histories with 20 releases and two held descents each. Reset the physical starting pose for each attempt and keep memory within a history. Vary the background, optics, blade placement, joint perturbations, compliance and rebound. After the first six drops, change grip and wrist camera orientation together by about two degrees. After four drops turn them the opposite way. This keeps the relative blade appearance familiar while the external camera sees a new scene. On two later returns restore an earlier background. No setup identifier or switch signal enters the controller.

| Offers | Update from flights | First lesson and two-camera inference | Update but forget old references |
|---|---:|---:|---:|
| Cold starts | 1/4 | 1/4 | 1/4 |
| Before slips including cold | 13/24 | 13/24 | 13/24 |
| First after new rotation | 1/8 | 1/8 | 1/8 |
| Three follow-ups per rotation | 16/24 | 4/24 | 16/24 |
| First on return to a familiar scene | 6/8 | 3/8 | 1/8 |
| All return offers including first | 15/24 | 7/24 | 10/24 |
| All offers | 45/80 | 25/80 | 40/80 |
| Through fourth / total active hits | 39 / 197 | 17 / 137 | 33 / 174 |

A success requires active second and third hits after a passive opening. After a new rotation all eight first attempts ended at the edge. Updating gave four active hits vs eight using one lesson, and worse mean absolute tilt (3.21° vs 2.14°). On follow-ups the error fell to .42° vs 2.14°, with 62 vs 25 hits and 13 vs one through fourth. Pair gains by history were 3, 2, 2 and 5. The extra errors immediately after changes reflect the cost of believing a stale reference. [CL994](../cl994_last_flight/README.md) isolates the last observation.

- The update with erasure matched every follow-up count. Keeping older references mattered on the first return to each familiar view, with 27 hits vs six. This comparison tests preservation of a calibration across setup changes within one task.
- The full learner gained 21 pairs and displaced one on 99241 vs one lesson. The .74 ball yielded 17 vs nine pairs and .83 yielded 28 vs 16. Median longest run two with updates, maximum six. Ten missed activations vs nine. All missed drops lacked a flight correction. No held play or early movement.
- Measured over 75.87 paired active seconds, updating vs one lesson gave 14.09 vs 14.46 turns/s, 1.75 vs 2.27 rapid turns/s, median speed 15.63 vs 15.50°/s and jerk per speed 653 vs 671. See the results for issued commands, all axes and motion after stops.
- Two-second cutoff, assisted preparation, two simulated cameras, [CL985](../cl985_roll_gap/README.md) control and [CL991](../cl991_descent_replay/README.md) veto in every condition. The tests leave known false activations elsewhere. No new physical, table or skill-transfer evidence.

With CL989 dependencies run `python -m scripts.continual.native_batch slip_history 0 1 2 3` then `python -m scripts.continual.slip_history_score`. Reconstruct each prediction from earlier observations and verify each unique physical execution. 731.24 Python CPU seconds excluding Node.
