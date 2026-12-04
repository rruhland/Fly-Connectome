# Can rehearsing rewarded movements prevent forgetting?

The learner started from the same TT487 direct arm in all three conditions. A new correction learned recurring errors against the teacher using 51,868 public camera/body examples from release-excluded predictions. A second version rehearsed 1,697 inward camera/encoder observations that had preceded 47 real legal arm returns on 12 earlier points. Updating the same tree leaf estimates toward zero change protected some prior movements. The partitions and teacher-derived examples were identical for both versions. No teacher, near-side solver, native ball state or collision clock ran inside the actor. The rehearsal design draws on [experience replay for continual learning](https://arxiv.org/abs/1811.11682).

| Complete ordinary points | Controller | Returns | Median | Opening faults | Physically answered |
| --- | --- | ---: | ---: | ---: | ---: |
| 12 previously practiced | TT487 incumbent | 47 | 3.5 | 2 | 47 |
| | Teacher-error correction | 26 | 1 | 5 | 26 |
| | Same correction plus rewarded rehearsal | 51 | 2 | 4 | 51 |
| 12 fresh | TT487 incumbent | 51 | 2 | 4 | 49 |
| | Teacher-error correction | 35 | 2 | 2 | 35 |
| | Same correction plus rewarded rehearsal | 34 | 1 | 4 | 33 |

Rehearsal recovered prior **total** returns, from 26 to 51, but even on the practiced starts four points faulted immediately versus two for the incumbent. On the fresh starts rehearsal lost one formerly legal opening and rescued one formerly missed opening. Teaching only from prior errors rescued two previously missed openings and lost no incumbent opening, but later faults still cut total returns from 51 to 35. All 12 openings were playable in both panels. Keep TT487 as the comparison policy. The candidate that reached 16 on fresh start 4274 also dropped a 15 to one on start 14450.

Before and after each physical comparison, the prior 12-return reference reproduced its complete signed controls, native events and placements. Reuse of original practiced baseline tapes also passed an exact reissue of the first practiced point. The initial TT488 assessment became practice data for this study. All fresh TT497 results are from different measured openings.

[Fresh scorecards](transfer.json) · [Practiced scorecards](practiced/retention.json) · [Rehearsal receipts](rehearsal.json) · [Frozen protocol](protocol.json)

## Opponent coverage on the current learner

Six prospective assessment rosters now contain **457 legal returns** from the unmodified TT487 policy. The TT478 physical opponent answered **454 (99.34%)** and missed three. There were 88 distinct starting games and 91 ordinary points, including five points with no playable first delivery. Compact starts had 282/283 legal shots answered and lateral starts 172/174. The 95% interval resampling whole starts within each original cohort was **98.54–100%**. The per-shot Wilson interval was **98.09–99.78%**. Each counted answer had a far paddle contact and legal bounce, and opening services earned zero.

This is a post-hoc census of prospective test rosters with different enrollment schemes. The separate preassigned opponent qualification had 431/435 answers on 240 starts. The direct policy and qualified opponent in the primary win-carry assessment remain the versions to beat.

[Receipts, three misses and uncertainty](opponent-audit.json) · [Original qualification](../tt478_short_footwork/README.md)

## Reproduce

Use the project simulation Python for the preparation, physical runs and audits. The tree fit requires scikit-learn and does not load the simulator.

```sh
python -m scripts.experimental.tt497_earned_rehearsal prepare
python -m scripts.experimental.tt497_fit_trees
python -m scripts.experimental.tt497_earned_rehearsal play
python -m scripts.experimental.tt497_rehearsal_retention
python -m scripts.experimental.tt497_opponent_audit
```
