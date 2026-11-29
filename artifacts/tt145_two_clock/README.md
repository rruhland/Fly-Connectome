# Replan the later stroke from the body an early move would actually reach

The stock 21-control-frame planner first searches at visible y < −0.49 m. Its extended verification repeats the final reference. Its one-pass raw-field proposal is not a reevaluation of the learned motor search from each hypothetical reached body. TT56 retrieved 43-frame open-loop tapes, TT48/61 predicted movement or lead from past receipts, TT57 fitted body-value associations, and TT83 expanded the existing late search. TT113 physically researched early alternatives and tried an aligned fixed suffix. None performs a state-dependent learned late search at the end of each candidate early movement. [Earlier long tapes](../tt56_long_motor_memory/README.md) · [Lead learning](../tt61_motor_lead/README.md) · [Population baseline](../tt83_population_search/README.md) · [Early outgoing work](../tt113_outgoing_families/README.md)

## A genuine two-clock controller

The early decision needs two recent, distinct, consistent inward stereo estimates. The clock and candidate selection use only the current public image trajectory, encoder pose and issued references. Up to six broad, rate-limited preludes come from the normal optical field, time-advanced versions of that field and actual previously credited joint paths. They may differ by up to half a radian in their intended joint preparation. An unchanged centered nominal twin exports the full integration state after each prelude. This is not an install of the physical playing arena. The native wrapper refuses a launched arena or an opponent card and its normal result/feedback/issued rate traces are bitwise compared against the reviewed unmodified kernel on the diagnostic. In a synthetic smoke check the exported states shared the intact incoming p/v and had 0.309 rad of attained joint separation.

At this predicted near-side entry a separate branch calls the ordinary learned late search, including its learned fragments, field, temporal readout, ordinary refinement and robustness choices. It predicts five actually issued control frames and replans from their acquired state. Future virtual observations are model predictions, never a later real camera reading. These later choices are appended to the corresponding early candidate and the combined native trajectory is scored from the original early state in three plausible initial worlds. Controls attach the same neutral late tape to every prelude, or hold its end reference instead. Any live early selection is bounded, interruptible by new public disagreement, and relinquishes control at the actual ordinary late gate. It cannot issue the simulated late tape on the real arm.

The archive contains genuinely missed original centered natural lows, ordinary native misses and actual ordinary scores on disjoint releases. One source had no misses at or above 1.047 m, so three untouched ordinary misses came from the existing disjoint TT123 and TT143 tapes. No aim or trajectory was altered. The preliminary export sometimes hit a purely numeric cutoff at the exact final control tick. The retained correction extends that cutoff by half a tick without advancing any actual or simulated candidate frame count. [Frozen final docket](protocol.json) · [Initial diagnostic](authority-initial.json.gz)

## Earliest public planning test

| Natural archived offer | Available early prelude | Model outcome |
| --- | ---: | --- |
| 10085, missed central low | 17 ticks | Neither neutral nor any changed prelude produced a modeled legal stroke |
| 6500, missed wing low | 20 ticks | A reached-state learned tail turned several nominal fixed-tail rejections into 3/3 modeled legal responses, but all contacts were rim and neutral was itself modeled legal |
| 3256, missed ordinary | 22 ticks | Neither neutral nor any changed prelude produced a modeled legal stroke |
| 7494, scored ordinary | 24 ticks | Even its neutral whole trajectory failed to recognize the actual normal return |

Reached model joint differences were approximately 0.55 rad at most. The modeled continuation changes legality, so a long hold and a reached-state receiving policy are not interchangeable. This does not make the predictions accurate enough to promote. The ordinary continuation would already be protected on 6500 under the model, and there was no robust new inboard score. The disjoint promotion set was not opened. [Early camera input, six achieved handoffs and complete model comparisons](authority.json.gz)

The subsequent single 6500 check is explicitly exploratory because the modeled arm on neutral already returns it at the rim. The two prelude choices are fixed from the above public-only calculation before playing. One prelude has a 3/3 coupled model answer and a nominally failed shared fixed tail. The other is the strongest held-reference alternative. The actual next arm move in both cases is still the normal closed-loop late receiver, not a pasted late tape. Separately, the four unmodified actual incoming balls are used to compare model p/v error over the no-contact window and one fresh public reobservation to a common late forecast clock. Actual p/v is evaluator-only. [Exploratory protocol](exploratory.protocol.json)

## Native motion changed the impulse, not the score

All three 6500 arms received the exact same actual far hit and near bounce. The two new cases issued 19 early controls, then released to the unchanged real closed-loop late policy. Relative to stock, the reached encoder pose changed by up to 0.277 rad with the fixed-scored prelude and 0.138 rad with the nested-scored prelude. All three arms touched the ball and none landed legally.

| Actual 6500 policy | Longitudinal ball speed after separation | Vertical speed |
| --- | ---: | ---: |
| Stock | −2.636 m/s | −1.925 m/s |
| Fixed endpoint-ranked preparation | −1.100 m/s | −3.028 m/s |
| Learned-tail-ranked preparation | +0.655 m/s | −2.877 m/s |

The learned-tail-ranked preparation did turn the real ball forward. It still drove it down, into the floor. This is a changed physical impulse and no native rescue. All six physical receipts, including the additional ordinary calibration continuations, independently reproduced without CAD penetration. The old archived 3256 ordinary miss was scored and answered by the currently frozen ordinary receiver on the same physical offer without a prelude. The center low still missed and the routine scored control still returned. No qualified new early choice or further live assessment opened. [Exact original-body actions and refereeing](exploratory.json.gz)

## A short reobservation can fix the early forecast phase

The comparison is deliberately at the same later control tick, before any learner-racket contact. It contrasts the original early RGB p/v rollout with a new public p/v fit from the first fresh exposure at least four ticks later. The trajectory forecast is reinitialized at that observation and allowed to propagate only the remaining time. There is no privileged rebound or true velocity correction.

| Original natural offer | Position error, first → refreshed | Velocity error, first → refreshed |
| --- | ---: | ---: |
| 10085 | 17.54 → 17.52 mm | .154 → .172 m/s |
| 6500 | 22.76 → 19.66 mm | .089 → .050 m/s |
| 3256 | 26.51 → 9.83 mm | .070 → .033 m/s |
| 7494 | 120.77 → 26.63 mm | 4.08 → .097 m/s |

On the ordinary 7494 return, the initial nominal world was already on the wrong side of the near rebound at the common clock. One fresher exposure fixed that gross phase error and still left 20 control ticks until the model handoff. The same ball correction held in all three 6500 arms, so it is evidence for reobservation before expensive future search, not evidence that moving the arm actively reveals the ball. This small noninterventional reobservation check does not establish a new legal return or a calibrated distribution of errors. [Matched-time measurement report](early-errors.json)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt145_two_clock smoke
python -m scripts.experimental.tt145_two_clock authority
python -m scripts.experimental.tt145_exploratory
python -m pytest -q tests/test_tt145_two_clock.py
```
