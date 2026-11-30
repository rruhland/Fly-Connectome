# TT224: a transferable forecast-reliability readout did not earn an actor test

A fixed, reward-trained readout correctly ranked the paid arm on **6/10** historical same-clock paid/missed comparisons. The original forecast score ranked 5/10 correctly; a smaller score/agreement/lead-only calibration also ranked 6/10. Richer forecast geometry supplied no additional ranking gain. The sealed gate failed, so no actor, changed command, new game or additional native control was commissioned.

The broader audit also changes the interpretation of persistent “ordinary” failures. On the three requested courses, balls projected above 1.025 m were returned about 99% of the time. The much weaker range was 1.000–1.025 m. Most misses there still touched the blade, often after accepting a weakly supported nominally legal plan. This is not evidence for a generic own-body observation error, simply more nearest-root memory, or an untested global commitment change.

## Actual ordinary-course structure

Each entry is an actual native payment over delivered opportunities with the established evaluator projection to y = −1.53 m. These are diagnostic height bins, not policy inputs or exact sampled deep-plane measurements. The cohorts overlap in starting releases and some actual trajectories; their denominators must not be pooled as independent trials.

| Complete source course | Games / own returns | Below .99 m | .99–1.00 m | 1.00–1.025 m | At least 1.025 m |
|---|---:|---:|---:|---:|---:|
| TT211 opened short curriculum | 32 / 242 | 4/19 | 5/10 | 29/38 | 204/205 |
| TT187 ordinary continued learning | 96 / 507 | 10/46 | 8/20 | 68/106 | 421/424 |
| TT198 learned reuse | 24 / 151 | 4/17 | 0/4 | 23/28 | 124/125 |

Among misses at or above 1.00 m, TT211 had 8 touches in 10 misses, TT187 32 in 41, and TT198 5 in 6. At least one nominally legal choice was accepted on 8, 23 and 5 respectively. TT211 and TT198 had no two-jitter-success choice on those failed approaches; TT187 had four. A private legal forecast is not an actual safe impact.

Timing is recorded causally: an event at simulator control step `n` occurs during the command at index `n−1`. A search at `n` cannot have caused that earlier first contact. Many failed approaches have an expired last installed motion, while almost all paid approaches contact within their last installed lease. This is an association, not evidence that extending an old rejected plan would score. Earlier [TT39 full commitment](../tt39/commitment-replication.md) reduced 223 returns to 117. [TT42 checked execution](../tt42/direct-execution.md) and its stronger [TT46 port](../tt46_checked_execution/README.md) produced mixed whole-trajectory changes without a demonstrated first-changed-ball rescue. TT224 did not repackage those policies.

The existing [TT103 own-body audit](../tt103_own_body/stock.json) already found negligible error in nominal paddle position/face/velocity at ordinary stock search clocks. An improved encoder observer was therefore rejected before implementation. Faster root-first search was also screened: directly earned, two-jitter-success final winners account for only 92/1,083, 215/2,438 and 54/700 search calls. Those counts do not measure the cost of a hypothetical early-exit gate or prove that it would select the same root. The `optimistic_whole_cpu_ceiling_using_TT167_share` field in the raw diagnostic is only an **equal-cost-per-search projection** using TT167’s 44.6% native share; it is not a measured or rigorous CPU bound, since call costs differ. No speed improvement is claimed.

## A distinct, cheap learning test

TT224 tested whether actual own-return rewards can calibrate a model's *current candidate forecast*, independent of root identity. This differs from TT198's action-identity associations, TT43's predicted risk of the **next** receive after a paid shot, and the old TT46 phase/agreement-only reliability counts.

Training used 893 distinct actual approaches and 2,578 accepted forecasts on 30 release IDs, including 56 missed approaches. Literal shared physical/command histories were deduplicated. All 18 TT171 causal-pair release IDs were excluded from every training source. An accepted forecast must precede actual contact/termination by at least three control intervals and predict at least that much remaining lead. Forecasts within an approach share a total weight of one, preventing adjacent replans from masquerading as independent trials.

The 13 inputs are the recorded public position, selected quality, jitter agreement, forecast contact delay and seven predicted outgoing consequences. A fixed linear/absolute/squared feature map with ridge penalty 10 is fitted by weighted least squares to actual legal-return bits. There is no backpropagation, game ID, stroke label, hidden physics, teacher motor command or changed target. The state-only control uses public position; the smaller model uses quality/agreement/lead. Because the archive lacks complete public velocity/body channels in these notes, the state-only model is an intentionally limited control.

| Four-fold, whole-release held prediction | Weighted Brier error |
|---|---:|
| Public position only | .05622 |
| Quality, agreement and lead | .04227 |
| Full forecast geometry | .04153 |

This small classification improvement was insufficient. Ten TT171 best contrasts have both actual candidate forecasts at the same decision clock before their first different command, the same recorded current public position, and a first divergence within the five-clock lease. Each is a genuinely paid-versus-missed physical continuation from an exact common action/event prefix. They are familiar historical research cases, not new blinded games.

| Held release | Original quality picks paid | Full readout picks paid |
|---:|:---:|:---:|
| 10762 | Yes | Yes |
| 15541 | No | No |
| 4888 | No | Yes |
| 6500 | Yes | Yes |
| 5558 | Yes | Yes |
| 11185 | Yes | Yes |
| 12302 | Yes | Yes |
| 8314 | No | No |
| 3154 | No | No |
| 13176 | No | No |
| **Total** | **5/10** | **6/10** |

The score-only calibration fixes the same one ranking. Position-only ties every pair. No parameter or threshold was changed after this result. The registered requirement was at least eight correctly ranked pairs, at least two more than both original quality and the smaller learned control, at least three repaired original errors and at most one new error, with no worse cross-release Brier score. It failed three of those substantive ranking requirements.

Even a pass would only have justified checking whether both actions were available in the unchanged ordinary candidate pool and common forward belief. Their existence in different historical policies does not establish that prerequisite. The actual outcome also includes later closed-loop commands, so it is not a signed causal derivative of one candidate's early action. The fitted models remain diagnostic JSON, not an installed selector.

## A targeted control gap and a credit hypothesis also lacked support

One distinct alternative was to continue an already nominally legal reference buffer only when the ordinary public observation becomes invalid after the five-clock lease, stopping at its own predicted contact plus two clocks or the 21-clock horizon. Outgoing observations and intervening nonlegal preparations clear eligibility. This would bridge a camera gap rather than impose global commitment or invent a stroke.

On all 32 complete TT75 original-controller public tapes, twelve receives contain an invalid public input in their last 21 pre-contact clocks. **None** has the combination needed for that extension: an expired but still relevant nominally legal buffer with no intervening replacement. There are zero eligible pre-contact controls. This does not prove all occlusions harmless; it rejects this specific remedy on the available complete public-input evidence.

A second check asked whether delayed reward commonly credits a motion selected after the ball already left the near paddle. All 57 positive TT198 reuse labels and all 44 positive TT204 continuation labels were issued before actual first contact. Their five direct negative labels also precede contact where contact exists; one labels an actual whiff. A broad credit-boundary repair has no support on those two courses. `gap-and-credit.json` retains the exact source hashes and timing counts. These native timestamps are evaluator-only diagnostics, not proposed actor inputs.

## Scope, cost and reproduction

The sealed readout protocol is `9154b4d3f74fbdc31ff00986a41ebcdc4970a951d4e85791b33cedc6410d28a2`. The measured archive fit plus primary diagnosis used 2.049 CPU / 6.588 wall seconds; the separate public-gap/credit scan has its own clocks in its receipt. Python imports and earlier exploratory archive reads are outside these clocks. **All TT224 work used zero new native controls, renders, practice attempts or full games.** Existing physical source costs remain with their studies.

The result supports protecting the already effective repertoire while acquiring genuinely informative, physically paid transition-contact evidence. It does not supply a new transferable motor response, nor justify a new long campaign on slightly improved prognosis. Standard controllers, sensors, memories, source tapes and other workers were left unchanged.

Reproduce the fixed tests from the repository root:

```sh
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt224_forecast_audit evaluate
PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  /workspace/Fly-Connectome/.venv/bin/python -m scripts.experimental.tt224_gap_audit
```

`summary.json` contains all ordinary miss records, causal lease bookkeeping, split/training counts, fitted coefficients, per-pair forecasts and gate arithmetic. `protocol.json` pins the complete inputs and fixed model/gate. The two scoped scripts are the only implementation additions.
