# TT2050–58 · Learn the rising motion, then test it against a reactive opponent

The clearest gain came from **changing the movement itself**. Five rounds of practice raised the rising stroke from 56 to 84 returns on 142 separate archived approaches. The ordinary arm earned 83 on those same shots. In live simulation the two movements complemented one another, but updating which one to use cost three matched returns. Neither candidate passed the live gate.

## Fresh TT1366 games

[TT2054](../tt2054_live_policy/online/protocol.json) drew 12 fresh complete starts for each role. The ordinary TT994 motor played all openings and continued learning on ordinary actions. Direct used the new joint stroke against every earned reply. Initial used the starting movement. The two selectors chose between TT994 and the new stroke using 71 previous approaches that were excluded from fitting the new stroke. Online alone updated that choice with the observed result of each chosen action. Memory continued between starts. [TT2055](../tt2055_policy_audit/summary.json) verified 21,034 commands, reconstructed the scores using an independent Cholesky factorization and compared first changes on identical histories.

| Role | Median | Total | Immediate failures | Partner replies | Consecutive multi-change | Low | Wide |
|---|---:|---:|---:|---:|---:|---:|---:|
| Online choice | 1 | 31 | 1 | 29/31 | 8/11 | 4/10 | 13/18 |
| Frozen choice | 3 | 40 | 1 | 38/40 | 14/19 | 6/12 | 19/25 |
| TT994 | 1 | 19 | 1 | 18/19 | 2/4 | 1/6 | 3/10 |
| Direct | 2 | 24 | 1 | 23/24 | 2/8 | 3/5 | 10/14 |
| Initial | 1 | 21 | 1 | 20/21 | 1/5 | 1/3 | 4/9 |

The online arm returned 18 of 29 earned replies including 14/22 changes on multiple dimensions. It returned 12/20 lateral changes, 8/13 depth, 13/18 pace, 3/6 angle, 1/2 rise and 15/23 spin. Three placements used fallback and two were returned. Two replies crossed none of the bounce change thresholds. None were nearly identical. Opponent impact intervals at the 10th, 50th and 90th percentiles were 1.55, 1.66 and 1.94 seconds. Low and wide refer to a public projection below 1 m and beyond 0.2 m laterally. The online player saw **zero** bounces beyond 1.10 m in depth. This short pilot cannot establish broad success.

The ten on start three comprised segments of two, two and six. Two opponent misses preserved the score. Each new serve added zero and only the next legal arm shot counted. All five roles lost the same opening immediately. Direct saved three and lost one first matched opportunity against initial, one net save short of the required three. Online saved three and lost one against TT994. The controls followed different paths once a decision changed.

### How updates lost nine returns

[TT2058](../tt2058_changed_awards/summary.json) found only three differences between the online choice and a frozen choice on the same inputs. All three were matched losses against the actual frozen arm. On 4539 a previous success on 5792 favored repeating the new stroke, costing four returns in that streak. On 14535 two earlier ordinary wins and three rising losses were each pivotal. Removing any one restored the frozen choice. On 12592 removing the rising loss on 9990 restored the winning stroke. The latter two streaks shortened by three and two. Single deletions leave all later recorded actions in place. They identify which experiences changed the current decision, without predicting a whole alternate history. Every pivotal observation moved preference in the expected direction. The problem is deciding when that observation transfers.

## Learning and controls

[TT2050](summary.json) pooled the outcomes of programs that succeeded together. Its local update reduced ordinary wins displaced from five to one but also reduced saves from 15 to 11. Both versions earned 93/142. Local updates alone earned 94. Stop grouping.

[TT2051](../tt2051_policy_practice/summary.json) began with program 40, the strongest rise using the learned TT2034 optical map on the earlier 133 approaches. Each practice round tested the current motor plus eight opposite pairs of joint variations on each approach. Legal returns took priority. For unsuccessful attempts the teacher used departure quality or proximity. A regularized least squares fit shared the preferred movement adjustments between public camera and body measurements. The direct controller emits a bounded joint sequence from one observation, with no rollout or privileged feedback. Practice used 11,305 simulated attempts plus 133 final checks. Center awards progressed through 50, 78, 83, 86, 86 and 89.

[TT2052](../tt2052_policy_transfer/summary.json) measured the final motor on archived physical continuations, with later arrivals fixed to the ordinary path. All have been studied before. They do not form a fresh rally test.

| Motor | Earlier test 87 | TT1850 24 | TT2044 prior 31 | Total |
|---|---:|---:|---:|---:|
| Starting stroke | 32 | 12 | 12 | 56 |
| Global correction | 44 | 12 | 13 | 69 |
| Permuted practice targets | 43 | 10 | 11 | 64 |
| Learned | 54 | 15 | 15 | 84 |

Of the learned stroke's 84 wins, 68 also succeeded one tick early and late. It saved 23 ordinary misses but spoiled 22 ordinary wins. Placing it in the previous large library raised online returns from 93 to 95, below the required 96. The fresh two-movement pilot above tested a separate choice trained on examples excluded from the motor fit.

[TT2053](../tt2053_second_practice/summary.json) spent the same three rounds on another 71 approaches per condition. Each round used 17 trials per approach. Restart kept program 40 and its optical map. Anchors asked the additional correction to remain zero on earlier public inputs. Wins ignored updates from wholly unsuccessful batches and treated all legal attempts equally.

| Second practice | Initial | Round 1 | Round 2 | Round 3 | Earlier 133 revisited | Lost earlier wins | Separate 142 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Carry | 36 | 37 | 41 | 43 | 87 | 6 | 83 |
| Restart | 24 | 33 | 34 | 35 | 80 | 13 | 75 |
| Anchors | 36 | 40 | 42 | 37 | 90 | 2 | 84 |
| Wins | 36 | 38 | 42 | 39 | 88 | 6 | 83 |

Prior practice gave a 12-shot head start and an eight-shot advantage at the end. The four-shot advantage after round one missed the specified five. Anchors protected four additional wins but gave up six on the new set. Detailed feedback improved final practice by four over wins alone, then tied on the separate 142. All three prespecified tests fell short. These are teacher-assisted practice experiments.

## Wide opponent recovery

[TT2056](../tt2056_wide_reply/summary.json) inspected both missed shots in the online ten. Earlier defense forecasts found many legal bounces but no certified reachable reply. The new search explores wider blade yaw, lateral motion and contact windows. It keeps the original target draw, speed limits, table clearance, physical impact verification and timed receiver checks. It found 39 and 40 candidates respectively among 96 verified attempts. Its inherited probe only checked for a certificate when the last event was the award. Both awards were followed by table separation in the same tick.

[TT2057](../tt2057_wide_guard/summary.json) provides an opt-in fallback after TT1850 on wide bounces. It reissued each of four distinct recorded misses and checked the actual departing ball, including when the award was followed by separation. It recovered 7267, 7889 and 4537. The first two were development cases. On 14180 the fallback did not fire. The replay preserved the event prefix through the last legal arm bounce. It extended the original arm commands with zeros for nine and five ticks on the first two cases, ending at the opponent's answer. These are **opponent-only** recoveries. The original streaks and statistics are unchanged. A live player must handle the new replies before this partner can be evaluated on full games.

## Reproduce

Use the project environment with EGL and one thread per math library.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_tt2050_policy_practice.py
```

For clean generation run the experimental modules in order. TT2051 needs design then run. TT2054 needs design, then play with each role and CPU slot, then witness with each role. Its allocator reads previous manifests. Retain the original deck for exact replay. All other modules take no arguments. Avoid overwriting the retained checkpoints.

[Groups](../../scripts/experimental/tt2050_stroke_groups.py) · [Practice](../../scripts/experimental/tt2051_policy_practice.py) · [Transfer](../../scripts/experimental/tt2052_policy_transfer.py) · [Second practice](../../scripts/experimental/tt2053_second_practice.py) · [Games](../../scripts/experimental/tt2054_live_policy.py) · [Audit](../../scripts/experimental/tt2055_policy_audit.py) · [Opponent search](../../scripts/experimental/tt2056_wide_reply.py) · [Wide defense](../../scripts/experimental/tt2057_wide_guard.py) · [Changed awards](../../scripts/experimental/tt2058_changed_awards.py)
