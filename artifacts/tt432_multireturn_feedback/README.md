# TT432 · Teach the direct joint learner to continue the rally

TT431 acquired a genuine single-receive skill but made some later play worse. TT432 keeps its expressive continuous motor map and the exact unchanged TT411 central pupil as the reference. It changes the reward target to multiple actual legal and powered replies made in one uninterrupted physical point. Earlier tiny whole-point trims, such as TT421, did not optimize this motor map or have its per-joint authority.

## Result

The multi-return reward found genuine longer play in practice, but no learned map passed independent multi-point validation. The original TT411 controller stays in place. The twenty fresh complete-game starts remain untouched under the sealed no-promotion rule. There is no broad or deployment gain to claim.

All 530 native trials resolved without technical censoring. The 50 starting controls, 384 optimization trials and 96 fixed validation trials reached 443 natural point decisions and 87 fifth powered answers. In 291/384 population trials the actual issued correction exceeded 0.1 normalized joint rate on at least one joint. The short-to-five course took about 9 minutes 18 seconds wall on four workers, excluding the failed initial encoding preflight. Physical rollout CPU was about 2,031 seconds in total. The audit keeps each chronological signed command, native event list, exact incoming hash and far failure.

| Fixed validation on all 12 starts | Powered answers | Median own returns | Zero-return points | Points reaching five |
| --- | ---: | ---: | ---: | ---: |
| Unmodified TT411 | 30 | 1.5 | 2 | 4 |
| G1 candidate | 19 | 1 | 2 | 1 |
| G2 candidate | 21 | 1 | 2 | 1 |
| G3 candidate | 22 | 1.5 | 3 | 1 |
| G4 chooses unchanged TT411 | 30 | 1.5 | 2 | 4 |
| G5 candidate | 24 | 1 | 3 | 3 |
| G6 candidate | 22 | 1 | 3 | 3 |
| G7 candidate | 22 | 1 | 3 | 2 |
| G8 candidate | 26 | 1 | 2 | 3 |

The G5 map took new practice release 15386 from zero to five legal consecutive own returns, each with a genuine powered opponent answer. G6 did the same on archival practice 3866. Both have exactly unchanged initial incoming fingerprints. G6 also turned the previously missed identical opening on 9243 into a scored and answered return. This demonstrates that multi-return credit can discover real stronger actions, but the two saved maps are **practice-derived seed skills**, not qualified whole-game policies. On fixed 10410 both maps turned the original paid opening into a miss at the same physical receipt, shortening its capped five to zero. Other validation losses still paid the same opening and got a powered reply, then declined during physically diverged later play. Simply learning to start or contact the ball is not enough to explain these transfers.

## What the measured cue separates

At the same public early inward gate, 3866 had optical (x=-.084) m and (v_x=+.019) m/s, almost the same height as paid control 10410, but (v_x=+.489) m/s on 10410. Their base yaw positions were +.400 and +.105 rad, with opposite signed yaw velocity (+.0105 and −.0341 rad per control). Wrist angles were −1.074 and −.757 rad. On 15386 the ball entered from the other side at (x=+.174) m and (v_x=-.575) m/s with base yaw −.377 rad. The new 15386 cue was reobserved through the identical signed baseline prefix, and comparators were extracted from actual archived public camera and encoder tapes.

The two rescued situations are distinguishable from 10410 in joint optical and body observations, but this does not give a safe binary rule. For example, the originally paid 13834 and 12734 are only .185 and .125 rad away from 15386 in encoder-vector norm, and failed 3051 is just as close optically as paid 13834. For 3866, the closest archival optical neighbor is paid 7115, whose body differs by .770 rad, while failed 2954 is only .120 rad away in body. The useful next proposal is to grow the correction only when several distinct nearby physical receipts confirm new powered returns and already paid neighbors remain protected. Neither a single optical distance nor blanket replacement across this family is supported. The two seed maps and retrospective distances are separate artifacts and make no new fit or held choice.

## Scored course

Every generation runs eight signed feedback maps on the same six independently varied physical launches. Two archival central openings were hard, two archival central launches had longer baseline rallies, and two genuinely new continuously drawn central starts enter each batch. TT411, TT419 and TT431 games reused as development inputs remain labeled as archival. Allocation used no new candidate outcome. Twelve additional disjoint validation starts include four previously hard and four longer held-back source points, plus four independent physically measured starts. Those select a model and are not a final exam. Twenty additional untouched measured launches are independently preassigned for paired teacher-free complete games if there is a new validated model.

The reward admits no geometric stand-in for a return. Every practice point reaches its native ending or the fifth actually returned and powered ball. A table bounce legally scored but unanswered is kept distinct from a powered reply. The initial measured launch's serve is not counted as an acquired near return. All repeated actions are issued against the same physically realized first incoming ball when delivered, and then each point follows its own actual trajectories without resetting to the next ball. The near learner sees only current and earlier public camera and joint state, and issues one direct bounded joint command per tick. The powered far opponent remains the unchanged central law. Training uses real outcomes and derivative-free updates, with no command targets, teacher or backpropagation.

After each block the developer validation checks whether the proposed map improves the incumbent while adding two actual powered replies over the entrance baseline and preserving the median, points with at least one stroke, and points with at least five strokes. The original baseline remains available. The final model, if there is one, enters the fresh complete-points comparison without further selection.

## Replay

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt432_multireturn_feedback seal
python -m scripts.experimental.tt432_multireturn_feedback train --cores 0 1 2 4
python -m scripts.experimental.tt432_multireturn_audit
python -m scripts.experimental.tt432_seed_skill_cues
python -m scripts.experimental.tt432_multireturn_feedback original
python -m scripts.experimental.tt432_multireturn_feedback learned
python -m scripts.experimental.tt432_multireturn_feedback report
```

Training can resume without new choices after audited baseline controls and after each generation. The initial archival parity preflight found a storage representation mismatch (native coordinate tuples versus archived JSON lists). Canonical JSON hashes showed the underlying physical events were identical. The current protocol preserves the same measurements and outcome rules with that encoding correction and a per-completed-baseline-point recovery checkpoint.
