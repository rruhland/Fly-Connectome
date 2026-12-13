# What prevents a legal return on the low rapid shots?

**Thirteen of 14 earlier TT2260 low arrivals have a legal return verified from the actual rally prefix.** The teacher chose a different movement in hindsight on each arrival. There is no evidence here of a 13-return rally. Six selected commands also survived both ±1 mm incoming height changes in isolated replay. Only five arrivals had such a solution from a different arrival's practice.

## A reach certificate and a legal return answer different questions

The opponent's [TT256 screen](../../scripts/experimental/tt256_reachable_opponent.py) checks the predicted incoming ball against a finite interior patch of an earlier attained paddle pose, with speed and timing limits. For 13 of the 14, the certificate used a recorded pose along a trajectory. One used a TT261 independent movement. A successful swing also needs a compatible approach from the current joint state, paddle motion sufficient to clear the net, and a legal landing.

[TT2366](../tt2366_native_reach/protocol.json) chose one earlier winning adjustment per solved arrival, favoring paired survival and breaking ties by index. For each, it launched the original point against TT2260, replayed every command up to the public optical onset, then substituted the 32-command stroke and held afterwards. All original prefix events matched after normalizing tuples to JSON arrays. Joint measurements matched exactly. Each replay continued through the referee's actual award. [TT2367](../tt2367_reach_audit/summary.json) found a maximum absolute departure component difference of 3.45 × 10⁻¹¹ m/s or less from the isolated trials. Eight selected strokes originated in practice on that very arrival. Other choices were possible.

**Launch 9990, reply three remains unresolved.** Its TT256 certificate does not establish a playable return. The earlier 67 TT2264 choices and 329 stored winners produced no award. [TT2365](../tt2365_last_arrival/protocol.json) tried two separate 256-attempt teacher searches for a stronger departure. Staged and ordinary movements made 90 and 100 face contacts respectively with zero legal returns. Keep this arrival in the assessment. These searches cannot prove it impossible.

## Where learned movements lose coverage

[TT2360](protocol.json) repeated every TT2353 movement with synchronized pre-impact ball, face, normal and velocity measurements. All original outcomes and both height checks on every winner matched. The [audit](../tt2361_gap_audit/summary.json) excludes any movement on the arrival that generated it for the comparison below. The TT2161 geometric face classification requires a center projection within 76 mm on the forward side. The two groups were defined by their prior paired outcomes. The table describes the known failures and does not estimate future success rates.

| Across earlier movements from other arrivals | Five with paired transfers | Nine without |
|---|---:|---:|
| Attempts | 1,424 | 2,853 |
| Touched | 1,290 | 1,895 |
| Face contacts | 501 | 557 |
| Legal face returns | 230 | 27 |
| All legal returns | 328 | 103 |
| Arrivals with at least one face contact | 5 | 7 |
| Arrivals with a legal face return | 4 | 2 |
| Median time from optical rise to contact | 10.63 ticks | 7.75 ticks |

Time is the median across arrivals of each arrival's median physical contact time relative to its original first public upward velocity sample at 60 Hz. The camera timing is taken from the original recorded player. Different attempted movements may change visibility. This is an estimate of the available response time.

On the nine difficult inputs, 103 nominal wins lost 189 of the 206 height checks. Of the lost checks, 169 reached the rim, 17 missed and three touched the face. The contact category describes the shifted trial. A nominal win may already have been a rim hit.

## Is there time to strike with the face?

[TT2362](../tt2362_face_access/summary.json) used actual table separation and the TT2242 geometric screen on an isolated native trajectory. It found an intersection with at most 65 mm offset on all nine and retained all nine after a no-load travel check. Requiring an approximately playable departure at normal speed up to 2.1 m/s left six. The joint speed and travel margin check left five, falling to two with shoulder and elbow at least 0.04 rad from their lower stops. The five previously covered inputs went from five to five, five, four and two respectively. These are sampled, approximate kinematic checks. They omit loaded dynamics and clearance, and exclude rim returns. The screen misses some attainable awards and admits 9990.

## Can measured local effects repair the failures?

[TT2363](../tt2363_local_response/protocol.json) used the other arrivals' movements as probes on each training approach. A teacher estimated how ten movement coordinates changed six contact measurements near eight promising strokes. It asked for an interior strike with an estimated impulse toward the opposite court. It tried three step sizes per seed, plus reversed directions and equal-length random directions. This needs repeated trials and privileged contact measurements during training. Shifted outcomes were reserved for evaluation.

| On nine difficult arrivals | Wins in 216 probes | Face wins | Paired wins | Arrivals with paired wins |
|---|---:|---:|---:|---:|
| Fitted correction | 39 | 22 | 3 | 1 |
| Reverse | 28 | 15 | 0 | 0 |
| Random | 15 | 11 | 0 | 0 |

[TT2364](../tt2364_response_audit/summary.json) attributed all three paired wins to index 4 on launch 4539, where same-arrival practice had already found a paired solution. The teacher improved nominal performance without meeting the three-arrival criterion. Preserve the deployed learner. Prioritize acquiring genuinely new paired solutions over tuning this regression.

## Reproduction

Use the environment from [TT2350](../tt2350_transfer_directions/README.md), starting with its artifacts present and the new output directories absent. Run each listed module separately with python -m scripts.experimental followed by a dot and the module name.

1. tt2360_coverage_gaps design, then run SLOT separately for 0, 1 and 2
2. tt2361_gap_audit
3. tt2362_face_access 0
4. tt2363_local_response 0
5. tt2364_response_audit
6. tt2365_last_arrival 0
7. tt2366_native_reach design, then run SLOT separately for 0, 1 and 2
8. tt2367_reach_audit

[Tests](../../tests/test_tt2360_coverage_gaps.py) rebuild the aggregate measures, fitted probes, final teacher search and selected commands from the archives. Full native playback occurs during TT2366 generation.
