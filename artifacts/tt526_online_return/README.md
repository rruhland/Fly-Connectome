# TT526 · Real carried return learning, one choice and one outcome per ball

TT526 tests whether the ordinary direct TT503 arm can learn **during normal play** which of three existing physical alternatives to send. It does not replay or branch inside a training or evaluation point. No teacher, planner, backpropagation, target landing label, hidden contact state, or future result participates in choosing or executing a near-side action. The unchanged TT478 physical opponent keeps playing, and a win on an ordinary legal return carries the count to a new normal serve.

## Experimental intervention

- The three available motions are **unchanged TT503**, the signed TT511 **+.04** reference composition, and the TT522 **−.22** brake along achieved physical joint motion. Both nonzero alternatives were witnessed under native actions before the course. They are direct current-camera/current-body feedback during the receive, not a queued or scored motion. The same limits still apply. Measured differences from the unchanged same-state emitted joint rate are logged, including options that clipping makes immaterial.
- One public causal cue identifies a receive and groups the optical cue `x + .12 vx` into left, middle or right. Each arm keeps successes and failures in each bucket and back-offs with at most three equivalent actual outcomes from the other buckets. The initial neutral prior is deliberately stronger than either alternative for ordinary play. There are no privileged short/long labels in the chooser.
- In all learning streams, a fixed prospective **32%** chance of an alternate probe uses the same stream/point/receipt ticket for both roles. Nonzero greediness requires at least three actually settled uses and a posterior legal-pay advantage over zero. Only the chosen movement gets **1 for a true own legal return or 0 for a played own fault**. A legitimate winner earns full credit as soon as its legal landing is awarded, before any far opportunity. A point with no actual feed or an unresolved receipt gives no reward. Powered answers and next own scores are evaluation measures, not discounts on winning shots.
- **Carried** and **reset** start from exactly the same table, act with the same options and randomization, and both learn within a real stream. Reset forgets before the next independent stream; carried retains earlier actual outcomes. Ordinary TT503 executes its usual direct motor throughout. Each runs the 16 assigned practice streaks independently. Frozen assessment receives 12 separate originally unplayed measured starts with independent continuation reserves. Initial/reset without exploration or updates has no eligible alternate and is exactly the ordinary action mapping, so its frozen comparison is the full recorded ordinary benchmark rather than a duplicated physics job.
- Not TT439 again. That earlier G5 test compared unequal warm/cold archives, six distinct signed joint options, and included a powered continuation bonus. TT526 has equal initialization, the same real pulse ticket for both controlled learners, and isolates **carrying** across naturally concluded streaks. Once play differs, a shared assignment does not make later balls comparable.

The protocol reserves all raw starts, continuation pools, width split and opponent seeds before play. The two cohorts are disjoint, as are all TT521's separately reserved starts. The independent score auditor checks every reward ledger against the actual public point and ball outcomes, all streams against their assigned openings, and every memory transition against only the chosen settled outcomes.

## Reproduce

Use the project environment with EGL and single-threaded libraries. The roles can run on different free cores.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt526_online_return play --role carried --core 2
python -m scripts.experimental.tt526_online_return play --role reset --core 4
python -m scripts.experimental.tt526_online_return play --role stock --core 4
python -m scripts.experimental.tt526_native_witness --core 2
python -m scripts.experimental.tt526_online_report
python -m pytest -q tests/test_tt526_online_return.py
```

[Enrollment and fixed rules](protocol.json) · [Retained carried state](checkpoint-carried.json) · [Action-only proof of first verified learning save](native-learning-proof.json)

## Result

**Real carry-dependent acquisition, but no stronger full-game controller.** The arm used earlier play to select one genuine new powered return and its frozen endpoint restored two exact held openings. It did not improve median or total held returns and failed to protect all previously paid shots. All 72 assigned streaks (76 native points) completed without substituted feeds or timeouts. There were no no-feed points in this cohort. The stages consumed about 493 CPU seconds and 569 physical simulated seconds, excluding the separate reissue.

| Actual cohort | Legal / offered | Powered | Median | Zero-return | At least 5 | At least 10 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Practice ordinary TT503 | 75 / 91 | 75 | 2.5 | 2 | 4 | 3 |
| Practice equal-init reset | 45 / 61 | 45 | 2 | 2 | 3 | 0 |
| Practice online carried | 59 / 75 | 59 | 2 | 2 | 4 | 1 |
| Held ordinary and unchanged initial/reset mapping | 52 / 64 | 49 | 2.5 | 4 | 2 | 1 |
| Held carried checkpoint | 35 / 47 | 34 | 2 | 3 | 2 | 1 |

### What learning actually changed

The first verified new powered legal return against reset appeared on the **fourth physical receive of 6863**, the seventh assigned stream, after about **45.35 actual play seconds** and **six materially changed received strokes**, including the one that scored. Both roles used identical signed commands through the first three paid returns and actual far strike, with the same fourth incoming at the same camera/body packet. The shared exploration ticket was zero. Reset's greedily chosen stock action touched and faulted onto its own half. Carried's previous received rewards made braking the supported greedy choice. Its −.22 direct brake changed six material command clocks, made a legal landing and drew an actual powered opponent answer, then the carried arm faulted on the fifth arrival. The independently reissued signed actions reproduced both event and placement tapes with **7,038 CAD checks and zero penetrations**. Native outgoing forward/upward components as an evaluator-only diagnostic were 2.82/2.78→3.08/2.83 m/s. This is an actual consequence of a carried reward update, not a scheduled exploration win or nominal model prediction.

At that decision the reset table had just one use of each action. The carried table had 21 stock, two tilt and three brake uses from prior and current settled outcomes. All three brakes had paid in the independent streams it had actually seen. The three estimates for stock/tilt/brake were about .767/.827/.851 and only brake met the nonzero use threshold. Stock as an entire separate game nevertheless earned 17 on 6863 using a different earlier movement history. The same-arrival causal save is narrower than progress on the whole game.

Across all matched practice trajectories, carried beat reset on three streams, lost two and tied eleven. The first eight scores sum to 36 vs 22 and the second eight to 23 vs 23. The +13 change on 3375 (2→15) starts at the **already legal second shot**, and the 9247 loss (6→2) likewise starts after changing an already paid departure. It would be wrong to label the later score differences as repairs or regressions on identical balls. Across 40 exact physically shared receipts with the required command prefix versus reset, there were 31 legal/legal, eight fault/fault and the one fresh earned powered rescue, no legal/fault. Compared to the unmodified stock practice trajectories, carried made **no** exact newly paid receive and did not lose any exactly paired paid one, even though its stream totals were lower.

The two learners got different actual exposure after those interventions. Reset forced 17 alternatives (eight tilt and nine brake) and never chose a nonzero action greedily. Carried forced 21 (12 tilt and nine brake), then picked 32 nonzero actions greedily. All 53 of its nonzero choices materially changed an actual joint command on a reached receipt. Carried paid 11/12 forced tilts, seven of nine forced brakes, 25/31 greedy tilts, and its one greedy brake. None of these unequal, action-conditioned exposure counts is a matched estimate of the effect of globally swapping an arm.

### Held transfer and retention

The carried checkpoint eventually preferred **+.04 tilt in all three camera buckets**, choosing it on all 47 held actual receipts. It did not develop a useful separate leave-stock-alone region. On strictly identical held openings, it repaired two touched failures and spoiled one previously paid stroke. Both new openings were legally powered and both streams reached two returns.

| New independent held launch | Ordinary → carried streak | Exact first receive |
| --- | ---: | --- |
| 4191 · compact | 0→2 | Touch fault → legal, answered |
| 13359 · lateral | 0→2 | Touch fault → legal, answered |
| 5087 · lateral | 4→0 | Legal, answered → touch fault |

All 12 originally assigned openings match physically and in the signed prefix. Seven existing paid openings stay paid, two existing failures stay failures, and the three above change status. No later trajectory differences counted as identical when their previous commands or exact flight disagree. The held streaks contain five gains, four losses and three ties. Two large losses stand out, 9871 at 27→4 and 4463 at 9→2. The six compact medians are 1.5→3.5 and six lateral medians 3→2, too small to substitute for the overall non-improvement. All official winners remain credited (three ordinary, one carried), hence legal exceeds powered when the far player failed to answer. The final held fault mix went from own-half/long/floor 8/3/1 to 5/2/3 with two other new faults. These are faults on each actor's induced rallies, not paired evidence across all shots.

**Keep TT503.** The online method did acquire a real exact opportunity and later generalized two first-return repairs, but choosing the same correction everywhere did not protect established game skill. The apparent advantage over an exploring reset mostly reflects changed rallies and does not beat normal physics. A next online mechanism would need an independently demonstrated way to retain safe stock movement on already successful states while assigning credit for what happens after the learned departure. Repeating the coarse update more often, or optimizing only the first legal landing, is not supported by these results.

[Complete native audit and per-assignment scores](results.json) · [Carried practice](practice-carried.json.gz) · [Reset practice](practice-reset.json.gz) · [Ordinary practice](practice-stock.json.gz) · [Frozen carried exam](held-carried.json.gz) · [Ordinary exam](held-stock.json.gz)
