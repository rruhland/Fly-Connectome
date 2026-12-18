# CL592 · What happens if one camera update is lost?

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/axis_rehearsal.py) · [Verifier](../../scripts/continual/axis_rehearsal_score.py) · [Evidence](results.json) · [Tests](../../tests/test_gravity_axis.py)

Use [the physical protocol](../so101_first_drop/REAL_TRIAL.md) only for disconnected checks. This file-only entry point adds CL588 effort to CL581 duplicate screening and the compact CL562 timestamped rehearsal. No hardware was accessed or commanded. These are simulated observation sequences at fixed exposure times. The motor tests exclude RGB processing and actual transport.

Reissued all accepted commands exactly after initial setpoint alignment. With 60 ms packet availability, 4 ms encoder delay, 3 ms calculation and 2 ms bus allowance the minimum modeled slack was 1.67 ms. Seven recordings finished. Frozen shifted A expired at tick 286. All 32 injected motor or bus stalls stopped at the affected exchange, and eight late encoder starts stopped at tick two before a proposal.

Across five measured repetitions per recording the online motor completed 20/20 with a peak 4.53 ms and just .13 ms minimum spare time. Frozen completed 12/20. Four attempts expired and four missed deadlines, peak computation 9.38 ms. Timing varies with host load. These runs cannot establish a reliable speed advantage.

For each record omit packet 6, 8, 10 or 12 individually. These are controller cycle indices. End comparison as soon as the recorded feedback no longer applies. Losing 6 suppressed the intended first action at 10 in all eight cases. Losing any of the other three caused expiry at the missing cycle, always before contact. On omission of packet 12 the first action at 10 had already been issued. An offline stop cannot undo that movement. Independent stopping, release evidence and validation of the entire delivery chain are essential.

Run `python -m scripts.continual.axis_rehearsal_score`. Primary implemented and verified this study. Reported CPU seconds were 3.79.

An additional file-path check on the two CL466 simulated RGB captures used zero surveyed roll and 25 ms camera transport. Online on center expired after 44 proposals, and online on changed completed with 19. Frozen on center stopped on timing after 35 and frozen on changed expired after 19. Repeating the first pair as the second blocked both recordings before calculation. These are hypothetical requests against unchanged feedback on the older recordings.
