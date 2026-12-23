# Control 23 · Does saved learning point toward the requested movement?

[Implementation](../../../scripts/continual/bounce_endpoint.py) ·
[Evaluator](../../../scripts/bouncing/endpoint_score.py) · [Data](mixed.json)

On the reused Control 20 mixed development drops, a saved inverse better
reconstructed the issued action on all three resumed fresh trajectories.
Its proposed command change had negative aggregate alignment with the
remaining endpoint error on all three. Being able to reconstruct the action
does not establish that the next change will improve the bounce.

For every send query with 2–44 ticks remaining, record the difference
between the persistent and fresh inverse outputs on the same internal
state. Only acknowledged exchanges can enter the queue. At the nearest
even horizon compare measured position and backward velocity against
the original joint goal projected to that time. Express the residual
in command units with the two corresponding CL646 table coefficients.
Accumulate the signed cosine with resolution floors. The positive
alignment divided by one plus the square root of support, capped at one,
weights the saved readout on future queries. Both motor fits learn only
from the actual issued command and feedback. Reset pending observations
at each drop. This statistic reflects later feedback and replanning, so
it cannot isolate the causal effect of the first action.

| Rule | Qualified rises | Total | Early | 12–20 cm |
| --- | --- | ---: | ---: | ---: |
| Fresh table start | 15, 16, 15, 16 | 62 | 14 | 50 |
| Carry | 15, 17, 11, 9 | 52 | 13 | 31 |
| Endpoint | 15, 10, 17, 16 | 58 | 14 | 41 |
| Reverse sign | 15, 15, 15, 15 | 60 | 14 | 48 |
| Frozen PAN | 8, 16, 16, 16 | 56 | 14 | 52 |
| Cold endpoint | 6, 3, 5, 6 | 20 | 13 | 10 |
| Original CL694 | 1, 1, 1, 1 | 4 | 4 | 4 |

The four fresh, carry, frozen and CL694 rise sequences reproduced Control
20 exactly. Original CL694 lacks camera turn compensation. Endpoint first
changed issued commands on exchanges 32 and 56 on the middle two releases.
Its gain of two and loss of six against fresh leave −6 without its best gain.
It evaluated 238 of 243 eligible queries. Remaining endpoints had no
matching feedback before the attempt ended. The logged inverse blend is
the independent Control 20 reconstruction diagnostic. The endpoint rule
uses only the direction statistic to choose its blend.

Stop at development. Keep Ready unchanged. No held replication or physical
claims. Run `python -m scripts.bouncing.endpoint_score mixed` using the
[Windows practice setup](../vision09/README.md).
