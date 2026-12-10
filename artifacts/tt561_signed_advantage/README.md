# TT561 — actual signed value of a deployable learned movement

TT558 collected 36 matched physical practice causes and 21 useful signed teaching choices, yet its wider direct learner never moved a joint differently on the held target cuts. The gate treated the weight of any non-winner as evidence against application, even when a coach tied an already-legal stock return. TT561 tests a different training signal. A concrete current-action interpolation is physically issued before a value model gets to decide when to use it. Its own score differences are the labels, not the mentor's outcome.

## What is trained and compared

The previous physically successful issued command differences supply the movements. A fixed old TT553 bank is available as a prior in every fit. For training each TT558 release, the candidate is built from the useful movements of **other** releases only. Six-dimensional causal vision, measured encoders and their recent differences, and the arm's own current issued reference and ordinary motor output form the feature. Signed joint deltas are interpolated locally from states and always obey the original control rails. The controller does not replay a stroke, access a future intercept, receive native contacts or run a near planner.

On each of the 36 registered actual later arrivals, the candidate and original TT553 are actually actuated from the same stock prefix. They both restore the original outgoing stock policy for the **next** received ball in this causal measurement harness. Differences of +1 and −1 represent a genuinely legal current return repaired or lost. When both returns are legal and actually answered, +.35 or −.35 records the next own outcome changing. A settled tie is zero, not negative. To enter the signed regression the intervention must physically issue an above-.025 normalized command difference and reach a measured encoder difference of at least .0002 rad before the first actual contact in either branch. Identical controls, nominal candidate-only direction, no-cut cases and unresolved follow-up are reported separately.

A single geometry-selected bandwidth aggregates positive, zero and negative realized values locally. The candidate changes control only with a positive estimated signed advantage and independent movement/value support. The old, functioning TT553 is the fallback. The model never treats a tie as an implicit point loss and does not tune gate thresholds on the reserved held receipts. Neither native trajectory data nor a real-time referee signal feeds the deployed actuator.

The 16 receipt holdouts are a separate set of release-disjoint archived ordinary TT503 states. They deliberately include deep and shorter lateral later faults and formerly paid controls. No whole game is selected into the fit. Original TT553/TT558 practice and TT556/557 replication roles are separate and all original files are preserved. [Frozen study reservation](protocol.json)

## Cross-source physically issued training result

Every assigned practice cut produced a materially different, actually observed arm movement while retaining the exact current incoming ball. These are relative to actual TT553 commands on the same body state and ball, not a teacher comparison.

| Factual control result | Count |
| --- | ---: |
| Newly legal current return | 5 |
| Same legal current pay, next actual stock return gained | 7 |
| Originally legal current return lost | 1 |
| Same legal current pay, next actual stock return lost | 4 |
| Material tie, both current returns legal | 10 |
| Material tie, both current returns missed | 9 |
| Non-material or unresolved | 0 |

The distribution is not interchangeable across widths and depths. There were four improvements and no regressions on the nine deep lateral practice receipts. The shorter lateral group had two improvements and one regression. Deep compact had four improvements and no regression. Shorter compact had two improvements and four regressions. The 19 actual ties are thus clearly different evidence from the five real losses. Tied faults are not useful returns. The 72 direct branches took 354.9 CPU seconds. [Enacted leave-one-release-out outcomes](observed-advantage.json.gz)

## Withheld physical outcome

**The signed-value reader moved and made one real new lateral return, but it lost more old skill than it gained.** The frozen plan did not advance to whole games.

| Sixteen independent archived held receipts | Count |
| --- | ---: |
| Physically different tested actions | 15 |
| New legal current return and actual reply | 1 |
| Old paid current return lost | 2 |
| Old paid current preserved, next actually received return lost | 1 |
| Material tie, both current returns paid | 2 |
| Material tie, both current returns missed | 9 |
| No material movement | 1 |

Old TT553 earned five powered returns. The new reader earned four. On the four deep lateral faults it issued actual different movement in every case, but neither role legally paid any of those balls. Across six shorter lateral targets it earned one new return, kept the two original paid controls, and tied on three other missed balls. The harms were compact. Two failures in the stock archive (9475 and 14457) had actually been rescued by old TT553 in this comparison, and the new reader displaced those exact earned movements. The third harm was 3723, where both actual current returns paid and drew a powered reply but the old next return was lost. [Frozen held grades](matched-results.json) · [Separate width/depth, signed effect, and cost tables](summary.json)

The positive held example was **6203, third incoming**. The real far hit, separation and initial near bounce matched under both heads. Both physically touched the ball, 2.1 ms apart. Old forward/upward separation was 3.26/2.21 m/s. The learned option raised that to 4.04/2.43 m/s, became legal, drew a genuine powered response, and the stock arm returned the next actual ball. This is a learned motion effect on an independent input, not a score-only prediction. At 9475 the learned option instead reduced forward speed 3.54→3.06 m/s while changing lateral motion substantially and lost the legal return. Those directions are measured native effects, not privileged live targets. The model's positive evidence from deep practice did not reliably disambiguate these different body/flight situations.

This test rules out two simple explanations by itself. TT558's gate suppressed real candidates, but lifting that veto was not enough. TT561 transferred one useful current motion and was able to produce nonzero motor behavior on 15/16 cases, yet its continuously interpolated movement did not reliably preserve or recover nearby paid play. No threshold or movement recipe was changed after the held results. The next substantive hypothesis would need a more discriminating movement representation or more actual paired learner-induced states, not a broader version of the same positive-score gate.

Held physical replay consumed 138.3 CPU seconds. Four targeted unit tests passed, and the archive of all paired issued controls, body observations, score transitions and unmatched cases remains separate from the TT558 collection.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt561_signed_advantage course --core 1
python -m scripts.experimental.tt561_signed_advantage held --core 1
python -m scripts.experimental.tt561_advantage_audit
python -m pytest -q tests/test_tt561_signed_advantage.py
```
