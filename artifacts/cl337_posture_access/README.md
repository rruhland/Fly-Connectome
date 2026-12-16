# CL337 · Posture at the cue separates later hits and misses

[Protocol](PROTOCOL.md) · [Diagnostic search](../../scripts/continual/posture_access.py) · [Verification](../../scripts/continual/posture_access_score.py) · [Scores](results.json)

For each of 22 later offers, use a sampled optical arm model to seed four fits, allowing both blade faces and either landing half. Choose joint angles and contact depth in the forecast subject to soft travel limits and an approximate blade/table clearance check. This is a training diagnostic. No contact teacher entered live control.

| Observed attempts | Measured cue posture | Initial ready posture | No travel penalty |
|---|---|---|---|
| Legal | 10/10 | 10/10 | 10/10 |
| Contact but fault | 3/5 | 5/5 | 4/5 |
| Missed blade | 0/7 | 2/7 | 7/7 |

The protocol miscounted the positive controls as nine. All ten were evaluated. Six were required for the diagnostic. Initial posture coverage gained 14491 and 14917. Granting a free posture also found candidate poses for the five remaining misses. This compares instantaneous positions under an approximate speed budget. It gives no guarantee that the movement is possible. In fact the free fit missed a contacted fault on 15198 that the other setups covered, showing sensitivity to local solutions. Proceed to [actual early recovery](../cl338_outbound_recovery/README.md).

Worker CPU 14.78 seconds. With CL161 settings run `python -m scripts.continual.native_batch posture_access 0 1 2 3` followed by `python -m scripts.continual.posture_access_score`.
