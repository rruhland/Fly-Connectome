# CL1053 · Replacing the learned response lost ten table returns

[Protocol](PROTOCOL.md) · [Transfer](../../scripts/continual/response_transfer.py) · [Control](../../scripts/continual/response_control.py) · [Audit](../../scripts/continual/response_transfer_score.py) · [Results](results.json)

Two complete table starts built the same inverse memory in every arm. Then read 40 [CL1052](../cl1052_blade_sessions/README.md) recorded drops, using only encoder readings, issued references and the starting reference for three pitch joints. Estimate the typical tracking error from the previous eight reference changes independently in both settings. Subtract the expected error at the desk and add the one learned at the table. Preserve unexplained motion. Add the resulting movement examples to the inverse and continue learning for six complete games. This is batch learning from another controller's actions. The tasks, corresponding joints and switch are supplied. Matching ticks across 30 and 60 Hz is an assumption.

| Experience written at switch | Returns across six subsequent starts | Total | Median | Zero |
|---|---|---:|---:|---:|
| None, current build | 8 8 1 4 3 1 | 25 | 3.5 | 0 |
| Replaced expected response | 10 1 0 2 1 1 | 15 | 1 | 1 |
| Raw desk data | 1 3 1 11 3 2 | 21 | 2.5 | 0 |
| Table prediction alone | 1 4 0 2 2 4 | 13 | 2 | 1 |
| Rotate residuals between joints | 6 2 0 3 2 2 | 15 | 2 | 1 |

**Reject the replacement.** Against the matched control it gained once, tied once and lost four times. Removing its largest win against raw left a deficit of 15 returns. Every variant wrote 280,800 overlapping scalar labels on top of 21,715 table labels. The volume, correlations, clocks and purpose of the movements all differ. This cannot establish which caused interference. Consider preserving context-dependent command statistics while sharing observable effects. Avoid treating a better command fit as retention.

**Compare controls from the same build.** The initial score audit stopped on an exact equality failure against [CL641](../cl641_follow_games/README.md). In the two prefix games the largest historical command difference was under 6e-12. The historical suffix had 4 1 1 2 6 2, just 16 returns. Using it would reverse the conclusion about raw transfer. We reran the unchanged carry controller and independently replayed all 40 games. Current builds matched the prefix, including requests and histories. Numerical drift was observed. The exact cause of later divergence remains unresolved.

Each game ran until arm fault, crediting only legal returns and preserving counts across opponent misses. These are six reused diagnostic starts per intervention with an older assisted player. No fresh roster, new milestone or conclusion about the current table frontier. CL1052 never reads these inverse updates.

Run `python -m scripts.continual.native_batch response_transfer 0 1 2 3` then slots 4–7, `python -m scripts.continual.response_control 0` then 1, and `python -m scripts.continual.response_transfer_score`. Completed recorded work 579.70 CPU seconds, excluding the interrupted scoring attempt.
