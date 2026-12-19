# CL605 · Physical test of readiness learned from joint bounds

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/ready_motion.py) · [Verifier](../../scripts/continual/ready_motion_score.py) · [Evidence](results.json) · [Tests](../../tests/test_range_memory.py)

Replayed from launch with original prefix to the previous legal credit. Each intervention then received the successful reference trajectory shortly after the recorded first inward observation. Only the earlier condition received this information immediately. This assistance includes future knowledge. It measures the physical effect of preparation on selected demonstrations. All deliveries matched and no clearance violations were recorded.

| Preparation | Low contacts | Low legal | Ordinary stable |
|---|---:|---:|---:|
| Historical original | 3 | 0 | 6 |
| Usual with supplied path | 0 | 0 | 5 |
| Low demonstrations only | 4 | 0 | 3 |
| Learned mixed preparation | 4 | 0 | 4 |
| Mixed with earlier path | 5 | 0 | 5 |

The learned preparation hit four of the six low shots and returned none legally. Even access to the successful reference path from the first inward observation did not rescue one. This reproduces the core limitation of [CL377](../cl377_shared_preparation/README.md) in an updated setting. Constraints on requested positions do not specify the velocities and realized movement at impact. No unassisted live score or median change.

For portable verification, removed the absolute checkout prefix from two source paths in each worker manifest. All source hashes and data were unchanged. Rechecking both archives produced the same scores.

Run `python -m scripts.continual.native_batch ready_motion 0 1`, then `python -m scripts.continual.ready_motion_score`. Primary implemented and verified this study. Reported CPU seconds were 220.38.
