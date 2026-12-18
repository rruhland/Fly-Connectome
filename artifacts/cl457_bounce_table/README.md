# CL457 · The sign of the tool correction transfers to a table opening

[Plan](PROTOCOL.md) · [Experiment](../../scripts/continual/bounce_table.py) · [Checks](../../scripts/continual/transfer_audit.py) · [Table recipient](../cl370_single_lesson/README.md)

Carry one effective wrist rotation from CL454 nominal and both large CL456 donors into 24 historical table openings each. The receiving motor uses CL368 imitation with assisted preparation. Reproduce the original controls and native results. Branch at the cue for each alternative. A stable return stays legal with both vertical ±1 mm perturbations. All three conditions share openings. The count includes the first opening, unlike CL370's 23 pairs.

| Tool | Original legal / stable | Carried | Saves / losses vs original | Direction only at 3° | Reversed | True angle |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 20 / 16 | 20 / 16 | 0 / 0 | 21 / 14 | 20 / 16 | 20 / 16 |
| +.11 rad | 13 / 9 | 20 / 15 | 8 / 1 | 21 / 15 | 6 / 2 | 20 / 15 |
| −.11 rad | 18 / 11 | 19 / 14 | 4 / 3 | 20 / 13 | 10 / 9 | 19 / 14 |

The scalar passed the test against unchanged on both rotations. **No precision advantage.** Carry lost one vs sign on the positive rotation and saved one while losing two on negative. Even knowing the true angle did not increase the legal count over the estimate. This is task-dependent reuse of an explicitly shared tool coordinate. It does not establish a common learned policy, self-selection of the right memory, retention or a new live streak. The mount is held constant across the switch by design.

Run `python -m scripts.continual.native_batch bounce_table 0 1 2` in the CL370 environment. Score with `python -m scripts.continual.transfer_audit`. Primary, 830 native branches, 51.33 CPU seconds.
