# TT435 · Does identified motor-effect experience transfer to later play?

TT433 showed a real change in ball departure on a neighboring physical receive, but only one newly paid start and no defensible rule for invoking that earlier stroke. TT426 could fit a goal-conditioned motion but often did not move the ball toward its intended optical goal. TT429 measured causal actuator effects yet lost existing returns when it replaced the original swing with a fixed block. TT435 keeps the original TT411 camera/encoder control and learns how a continuous bounded residual changes its own actual actions. It does not select or replay a previous completed stroke.

## First independently frozen comparison

The carried learner earned a genuinely new powered opening on a fresh release and outscored both controls on the prescribed compact panel. Its median was still one return, and the whole-point comparisons did not establish generally long rallies.

| Complete native points per role | Frozen TT411 | Initially empty, updating | Archive-backed, updating |
| --- | ---: | ---: | ---: |
| Chronological course, 16 points, own / far | 30 / 43 | 23 / 37 | 36 / 52 |
| Course powered answers / median own | 27 / 1 | 21 / 1 | 36 / 1.5 |
| Fresh holdout, 12 points, own / far | 23 / 32 | 18 / 29 | 30 / 41 |
| Fresh powered answers / median own | 20 / 1 | 17 / 1 | 29 / 1 |
| Fresh zeros / at least five / at least ten | 4 / 1 / 0 | 5 / 1 / 0 | 3 / 2 / 0 |
| Fresh eligible far delivery failures | 3 | 1 | 1 |

On the course the first carried-only exact new payment with a real answer came at ordinal five, release 13578. It went 0→2. The initially empty learner had no exact new paid opening and the archive-backed learner lost one exact previously legal course opening. The 6298 course point went 3→13 and is the largest contributor to the aggregate course gain. On the completely fresh holdout the changed opening on 7898 went 0→4 against original TT411. The original and acquired versions saw bitwise-equal signed commands through the far strike and exactly the same measured incoming ball. The candidate paid and drew a real powered answer. The carried learner lost no exact paid held opening, while the initially empty learner lost one. Across all fresh complete points the paired mean carried-minus-original difference was +0.58 (release bootstrap −0.42 to +1.67). The carried-minus-cold difference was +1.00 (0.00 to +2.25). Later diverged balls are not counted as matched saves.

The carried and cold policies gathered 25 and 22 genuine same-state signed probe pairs respectively, all resolved. Their probe CPU was 58.7 s and 51.9 s in addition to their 80.7 s and 61.0 s actual course-game CPU. The carried readout entered with 128 genuine archived action-effect contrasts, 117 with both outgoing height observations, and 120 learned encoder pulses. After its own trajectory it carried 153 action and 145 body contrasts. The cold readout ended at 22 each. One new carried probe pair failed to touch in both directions but still disclosed signed encoder motion. This is demonstrated acquisition support, not sufficient evidence that learning from untouched misses specifically caused a return gain.

Before their next physical sample, the carried encoder predictor had median signed response error 9.71 mrad against 15.08 mrad for zero response (17/25 samples better). The cold predictor had 12.19 against 12.85 mrad (11/21 better). On independently encountered measured height pairs, carried median absolute error was 14.2 mm against 17.6 mm for zero and anticipated 14/22 nontrivial height signs. Cold median error was 39.1 mm against 18.2 mm and anticipated 9/18 signs. Actual score changes were too sparse and poorly predicted (carried got one of three nonzero paired pay+power signs). An acquired body or height prediction is not an accurate legal-return prediction.

These comparisons test an archive-backed updated learner, not whether the new updates themselves added more than a stationary archive. The archive-only physical control reuses the same 12 releases explicitly to separate that attribution. A further fresh plan was independently sealed to confirm before any asymptotic or wider claim.

### Physical archive-only attribution

The same 12 held releases were replayed without any of the new course updates. The stationary archive made 27/36 legal own/far, including 24 that drew a genuine powered reply, with median 1. The added sixteen-point experience gave 30/41 with 29 powered, a paired change of +0.25 per point (release bootstrap −1.17 to +1.75). Archive-only already earned the exact first opening on 7898, so the new-course learner's 0→4 versus TT411 is not proof of a newly acquired opening due to this course. It went 1→4 versus archive-only. Updates restored the exact powered opening continuation on 12074 (1→7), but lost the static archive's already legal unpowered opening on 8762. New updates changed physical play in both directions without establishing a reliable gain beyond the prior. The [24-start confirmation](confirmation-plan.json) was independently assigned before this decision.

Run `python -m scripts.experimental.tt435_archive_control static --core 2` and `report` to audit that actual reissue. [Archive-only comparison](archive-control-results.json) · [All three first-course roles](results.json)

## Shared learner and three comparisons

All policies begin with the same TT411 teacher-free actor. The **carried** learner additionally starts with signed randomized physical comparisons from TT431 and three-clock encoder effects from TT429. The **cold** learner starts without those action-effect examples. **Frozen** TT411 never adds a correction or updates. Each receives the same 16 newly allocated physically measured central launches and independent opponent streams in the same chronology. The two learning arms probe their own actually reached body histories, so later trajectories need not remain the same across roles. Their fresh practice observations update the very next complete point. Twelve separate measured starts test all frozen endpoints with no probes, fitting or teacher.

A probe is a pair of real opposite changes around the policy's current continuous own five-axis residual. Both copies share the same physically reached camera history, joint pose and reference, ball and powered opponent through the decision. Each physically continues to a true own-score-and-powered-reply result, a natural loss or a labeled cap. The playing learner does not access native snapshots, true ball states or contact. Stereo-derived outbound height at y=−.65 m, time from confirmed visible reversal and observed partial outward travel are separate masked labels. Missing optical data do not become synthetic zero-speed contacts. Actual own official legal score and real powered reply dominate the correction. Untouched misses can still provide measured three-clock encoder effects.

The learned readout fits local multi-joint slopes to randomized actual differences with ridge regularization. It emits one signed continuous rate correction, constrained by the original controller's presently feasible motor command and public joint rails. A separately identified actual encoder response regularizes the correction; a null or unsupported estimate preserves baseline. No backpropagation, teacher, candidate search or action replay is needed at test time. Native measurements of pay and physical input equality are audit/training outcomes only.

## Replay

Use the original repository MuJoCo environment with single-thread native workers. Run the prior and then each course and held role. The historical TT429 body labels have five actuated axes while the new capture preserves six encoder channels. The carried wrapper adds a zero-effect non-actuated historical channel so the ledgers combine without changing the original five-axis fit. It resumes from the already completed first carried point.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt435_sequential_effects prior
python -m scripts.experimental.tt435_encoder_compat course --core 2
python -m scripts.experimental.tt435_sequential_effects course --role cold --core 4
python -m scripts.experimental.tt435_sequential_effects course --role frozen --core 1
python -m scripts.experimental.tt435_encoder_compat held --core 2
python -m scripts.experimental.tt435_sequential_effects held --role cold --core 4
python -m scripts.experimental.tt435_sequential_effects held --role frozen --core 1
python -m scripts.experimental.tt435_effect_report
```
