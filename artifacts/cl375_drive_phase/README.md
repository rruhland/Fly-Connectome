# CL375 · Correcting the timing and effort rescued six low returns with advance knowledge

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/drive_phase.py) · [Audit](../../scripts/continual/drive_phase_score.py) · [Record](results.json)

A fresh Astra 6.3 high reviewer, rally_alternative, identified braking in [CL365](../cl365_recovery_teacher/README.md). The teacher was already holding its final reference two ticks before contact. The primary checked encoder progression and retested the same nine future-informed targets. Shift reference lead from three ticks to one and keep it advancing through contact. Cross this with requesting a faster movement by changing the assumed impulse multiplier from 1.935 to the CL319 comparison value of 1.80. Native physics and the actual ball response stay unchanged.

| Intervention | Raw legal | Same delivery and clear legal | Stable | Saved / lost | Median center speed / request, m/s | Median exit error, m/s |
|---|---:|---:|---:|---:|---:|---:|
| Original early teacher | 0 | 0 | 0 | 0 / 3 | .003 / .244 | .964 |
| More speed | 0 | 0 | 0 | 0 / 3 | .070 / .550 | .791 |
| Later drive | 5 | 4 | 3 | 4 / 3 | .232 / .244 | .408 |
| Both | 9 | 7 | 7 | 6 / 2 | .573 / .550 | .332 |

All four hit nine. The CL365 early records reproduce exactly. Speed uses the learned optical center change projected on the intended normal during the interval containing contact, including collision response. The request refers to the surface contact point. Median absolute face angle relative to the intended posture for the combined intervention was .023 rad and median signed contact delay .271 ticks. Median forward and vertical departure errors changed from −.769 and −.530 to +.291 and +.100 m/s.

The combined teacher recovered all six original failures and kept one of three original wins. The other two wins count as displaced because frozen 10328 received a changed delivery and frozen 3092 leg 2 violated shoulder/elbow clearance. All seven accepted wins also passed both vertical ball shifts at six ticks before rounded arrival. These are nine selected movements from six distinct launch IDs. There is no new streak evidence. Using the future arrival to choose a target at the preceding recovery is privileged and too early for a reactive player. Test whether the arm can keep these options open until incoming motion is visible.

Under CL161 settings run `python -m scripts.continual.native_batch drive_phase 0 1 2 3` then `python -m scripts.continual.drive_phase_score`. 405.95 process CPU seconds excluding compilation and audit, 194.77 s elapsed. The audit permits a separation event on the same final tick as a terminal point. Native results and guard exclusions are unchanged.
