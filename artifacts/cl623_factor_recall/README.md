# CL623 · A single new experience changes which joints the learner recalls together

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/factor_recall.py) · [Verifier](../../scripts/continual/factor_recall_score.py) · [Results](results.json) · [Tests](../../tests/test_drive_rally.py)

**The first three lessons made all five joints look linked.** In [CL622](../cl622_visible_recall/README.md) this helped on familiar settings and hurt on new combinations. Keep those three lessons and add one practice shot per stream. On this shot pan and roll behave as in one earlier experience, and shoulder, elbow and wrist flex as in another. Hold out the reverse combination in each stream. All four new practice shots succeeded.

The learner sees encoder evidence from each attempt, with no reward requirement. It scores all 52 partitions of the five joints. Within each proposed group, the members can have different strengths but share which attempts had recurring strengths. For each possible pattern of recurrence, integrate each axis's likelihood over the strength grid. Average the products over recurrence patterns, using a concentration-one Chinese restaurant process prior for both partitions. The likelihood includes a 10% uniform component. At each control step each selected group independently retrieves a mixture of earlier responses and a broad prior using current observations. The controller gets no mapping or group identifiers.

All four banks chose a single group after three attempts. After the fourth, all four chose pan and roll together and the other three together. Posterior mass on that choice ranged from .20 to .63. The test uses the most probable grouping, with no certainty threshold. This exact enumeration is suitable for tiny banks. Its cost grows rapidly with the number of attempts.

| Memory | Familiar legal / 140 | Held combination legal / 140 | Held middle-axis error at write four |
|---|---:|---:|---:|
| No bank, online per joint | 82 | 83 | .322 |
| Three, whole or learned | 95 | 78 | .372 |
| Four, whole | 93 | 78 | .384 |
| Four, learned | 95 | 97 | .266 |
| Four, each joint alone | 85 | 87 | .441 |
| Four, rotate inferred groups | 92 | 87 | .389 |

On the held combination the learned grouping saved 22 and displaced three wins vs whole with four. The advantage was 13 on one roster and six on the other, still 16 pooled after removing the strongest launch. Vs one memory per joint it saved 13 and lost three. On familiar combinations one new win offset one loss vs three lessons. Familiar gain error nevertheless worsened from .141 to .208. The original unperturbed arm scored 97. It differed from the held-combination learner on eight outcomes.

**Scope.** Each row is measured from the same 140 native follow-up states with an assisted optical cue, nominal movement library and six common writes ending at a known command reference. No test writes enter future banks. The held combination was absent from that bank, but its outcomes on some of these development states were already seen under other readouts. CL622 alternated both recombinations. CL623 always uses the complementary one for the held test. Neither the median of full games nor general transfer across bodies can be inferred. This result motivates [CL624](../cl624_fresh_groups/PROTOCOL.md).

All command traces were reconstructed. The original player matched recorded contact and legality. Matching settings and roles were checked against CL622. Across 10,670 learned recall calls, median .157 ms, p99 3.10 ms and peak 67.72 ms with six overruns at 60 Hz, excluding bank construction, sensing and the base policy. Primary designed, implemented and verified the study. Recorded CPU time 213.85 s.

Use CL510 settings. Run `python -m scripts.continual.native_batch factor_recall 0 1 2 3` then `python -m scripts.continual.factor_recall_score`.
