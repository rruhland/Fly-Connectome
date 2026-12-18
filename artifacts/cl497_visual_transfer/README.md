# CL497 · Let the optical memory change the joints

[Plan](PROTOCOL.md) · [Simulation](../../scripts/continual/persistent_sight.py) · [Scoring](../../scripts/continual/persistent_sight_score.py) · [Evidence](results.json)

Only the velocity estimator changes across these six-second simulated first drops. Every arm uses the same table-trained updating inverse motor with [CL494](../cl494_deferred_read/README.md) timing. Each run resets to the table checkpoint. Public history replay independently reproduces the commands. A module name collision was corrected before running the simulations. The existing visual_transfer module is unchanged.

| Optical memory | Center flights | Combined change |
|---|---:|---:|
| Table then online | 4 | 7 |
| Table frozen | 10 | 6 |
| Cold online | 6 | 5 |
| Half | 6 | 4 |
| Original CL494 raw | 8 | 3 |

Online and frozen first chose different commands at ticks 84 and 64. Online lost four center flights against raw and gained four on the other release. Both planned tests failed. Frozen looked better on these two familiar releases. [CL499](../cl499_optical_retest/README.md) tests that observation separately. No supplied lateral bounce target is used. The starting posture, level blade, assumed gravity, calibration and controller structure still help. These trials do not establish independent acquisition of a bouncing skill.

Use [CL449 settings](../cl449_async_views/README.md), `python -m scripts.continual.native_batch persistent_sight 0 1` then `python -m scripts.continual.persistent_sight_score`. Primary, 141.43 worker CPU seconds in 104.10 seconds elapsed.
