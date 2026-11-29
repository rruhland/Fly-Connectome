# Can an actual missed command teach the direction of correction?

Matching a ball is not enough to match the body that had to play it. This audit retains only cases where the two policies received the same native far strike and near bounce, issued identical joint controls and produced identical native events all the way to their first different command, then differed in whether they legally returned that ball. A physically demonstrated success from the same attained state is a stronger motor label than a success on a nearby trajectory. It is still a label for a different *continuation*, not proof that one joint command alone caused the return.

Across the 976 games in the fixed expanded TT150 corpus and 192 additional completed TT151/158 games, there were 7,755 actual incoming receipts and 7,072 distinct exact far-strike/near-bounce fingerprints. All 12 of TT150's original measured mixed fingerprints survive the stricter causal test. Six additional fingerprints also qualify, for **18 different measured releases**. There are 66 comparisons if duplicated archive variants are counted, but they remain just 18 incoming units for learning. All 18 involved an actual near-paddle touch in both arms. The first differing signed control differed by 0.492–1.600 on at least one axis. It came 6–210 ms after the same near-table bounce and 50–323 ms before either paddle contact. [Fixed archive inputs, exact cases and all pair categories](archive-audit.json)

The deterministic split withholds 4888, 5558, 10762 and 11185 altogether. Separate native command-only prefix reconstructions render ordinary stereo and read encoders. On the four withheld releases the winning and missed arms are rendered independently and are required to match in recent RGB frame bytes, measured joints, issued references and the public ball estimate at the first decision. A cue unavailable then would be an abstention. No later sensor or outcome is used to supply an earlier cue. [Frozen readout and promotion rules](feedback.protocol.json)

## What is different from earlier attempts?

- TT43 fit the observed successful movement itself, then deferred to ordinary late search. TT136 fit a local action/outcome score from unmatched naturally played approaches. Neither provides the physically controlled direction of reversal from a losing action. [Temporal control](../tt43_servo/README.md) · [Local action credit](../tt136_local_action_credit/README.md)
- TT138 preserved signed paired outcomes, but its label included the current stroke and the *following* one. It also used nearby learned cues to admit an earlier full movement. TT171 uses only a literal first affected own-return flip, and learns a new continuous signed motion rather than recalling a teacher path. [Paired consolidation](../tt138_paired_consolidation/README.md)
- TT142 found two distinct corrective modes that did not align in one fixed phase frame. This asks whether a conditional, low-capacity action preference can benefit from more matched training examples, not whether all corrections share one global direction. [Closing-phase comparison](../tt142_feedback_impulse/README.md)

For each training release one state vector comes from the ordinary RGB ball position and velocity, blade pose derived from encoders, and recent own encoder and reference motion. A ridge fit learns a preference from the difference between the scored and missed actions at that same state. Its continuous action gradient changes the existing direct action by at most .28 in any normalized axis, within the same signed .8 slew cap. It does not pick a remembered action or search a candidate shortlist. Controls use the same bound and state but fit only paid actions, ignore the state dependence of the paired correction, or randomly flip whole pair signs. The closed-loop significance can only be tested in a separate native intervention if the locked first-command screen beats these controls.

## Genuine shared decision states did not make the signed rule generalize

All 18 ordinary public cues were available. The four independently replayed held pairs matched the earlier command and referee tape, the recent stereo frame bytes, and the current public cue and body measurements exactly. The archive-only possibility of comparing different already-attained bodies does not explain these held results. The reconstruction reissued 2,526 archived physical controls and used 36.70 CPU seconds. It did not issue any candidate action. [Actual cue and replay checksums](causal-cues.json)

The comparison measures improvement in normalized Euclidean distance toward the exact first paid action from the exact first missed one. Larger is better. Zero means the failed action is retained. The labels are not new simulated or real legal scores.

| Withheld release | Conditional contrastive residual | Context-free paired residual | Paid-only clone |
| --- | ---: | ---: | ---: |
| 10762 | +0.145 | +0.260 | −0.171 |
| 4888 | −0.194 | −0.124 | +0.362 |
| 5558 | +0.268 | +0.329 | +0.359 |
| 11185 | −0.061 | −0.101 | +0.104 |
| **Mean** | **+0.039** | **+0.091** | **+0.163** |

Only two of four held suggestions move toward the real correction by at least .04. The conditional fit loses to both substantive controls and falls below +.106, the 95th percentile of the frozen pair-sign null. The null distribution is a diagnostic against a fixed chance control, not an estimate of full-game significance. No native intervention or new learner opened. The paid-only readout did better on this *command label*, but has no physical qualification from this screen either. [Exact proposals, signs and held measurements](held-feedback.json)

The paid-only fit gets 10/13 signs right on axes whose held scored-minus-missed difference was at least .10. The pooled and conditional paired fits get 8/13. But the paid-only fit gets the single largest correction direction right in only two of four releases, compared with three of four for each paired method. On 10762 the actual difference is wholly wrist flex at −.712, and the paid-only model changes wrist flex in the opposite direction (+.088). On 11185 it has a favorable net distance because it changes shoulder pan and wrist roll toward the example, but still reverses the largest needed action, +.609 wrist flex. This is too inconsistent to open a separate paid-only physical test. TT43 already physically deployed a centered successful-only temporal command fit and TT106 deployed a related local linear fit on a different body. Neither used this exact held first-command model. [Per-axis signed evidence](held-axis-audit.json) · [Centered precedent](../tt43_servo/README.md) · [Canted-body precedent](../tt106_self_course/README.md)

The result leaves 18 usable, independent matched contacts as a dataset, not 18 copies of one correction. Each state still supplies only one scored and one failed continuation among several feasible ways to return the ball. A better next case would be multiple independently paid and failed **local** actions at the same attained decision state, measuring what each does to a useful outgoing impulse rather than assuming that one winning branch identifies a universal signed direction. This would distinguish reproducible local control effects from the arbitrary first differences between two whole plans.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt171_contrastive_motor_audit
python -m scripts.experimental.tt171_contrastive_motor_feedback seal
python -m scripts.experimental.tt171_contrastive_motor_feedback collect
python -m scripts.experimental.tt171_contrastive_motor_feedback fit
python -m scripts.experimental.tt171_contrastive_motor_feedback axes
python -m pytest -q tests/test_tt171_contrastive_motor_audit.py tests/test_tt171_contrastive_motor_feedback.py
```
