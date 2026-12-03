# TT431 · Real-reward training of a continuous central motor correction

The learner starts with the frozen TT411 direct central pupil. It adds one shared bounded motor map with independently fitted early, middle and late depth basis weights, plus terms for current optical position and velocity, measured joint state and rate. The correction can act strongly on several joints at once, but remains inside the same actuator rails, signed per-clock rates and joint limits. It is applied continuously to the student's current action, with a smoothly weighted early optical family check and brief ordinary handling of visual gaps. Beyond that family and after the ball departs, the original pupil remains in charge. There is no sequence playback, per-start parameter, planner, teacher query, hidden state or backpropagation in the learner's control loop.

## Result

Eight generations trained and checked a real motor skill locally, but did not improve fresh games. The selected generation-2 model protected all three originally powered validation returns while making the fourth, on 12142, genuinely legal and powered. Every best member from generations 2–8 reproduced that same gain without losing an existing legal or powered validation stroke. None added a different validation save, so the predeclared rule kept generation 2. Its 12142 gain used a legal rally net clip. Generations 3–8 later cleared the net on the same ball and all kept the actual powered answer, but were not substituted for the registered champion.

On 12142 both modes touched the identical incoming ball. The baseline bounced on its own side, 4.1 cm short of the net. The learned model increased native forward/upward departure from 4.236/1.168 to 4.529/1.505 m/s and raised the optical crossing at −.65 m from 1.069 to 1.147 m. It reached a legal far-table bounce after the net clip, and the far robot made a powered reply. The actual learner contact was at z≈1.046 m. No native pose, contact information or knowledge of this outcome entered the control law.

| All 16 fresh, paired natural central points | Unchanged | Learned |
| --- | ---: | ---: |
| Legal own returns / actually delivered far returns | 41 / 54 | 29 / 41 |
| Legal own returns with actual powered answer | 40 | 27 |
| Median / zero-return points | 1 / 3 | 1 / 3 |
| At least five / at least ten returns | 3 / 1 | 1 / 0 |
| Terminal touched faults / untouched balls | 12 / 1 | 10 / 2 |
| Eligible far failures / requests without a legal feed | 1 / 7 | 2 / 9 |
| Own opening pays / delivered openings | 13 / 14 | 13 / 14 |

Two points grew, five shrank and nine tied. The paired mean change was −0.75 returns per point (paired bootstrap interval −2.19 to +0.19). All 32 points reached a native referee decision. All 14 delivered openings and one later miss had genuinely identical incoming ball and signed commands through the far strike. There was no new or lost legal return on that exact set. On 13834 a legal opening changed from no far reply to an actual powered reply, without increasing the point's score. On 10410 the opening still paid, but a different departure ended the rally with no actual powered far reply, shortening the point from 11 to one. Physical long-point performance did not transfer.

The 320 physical optimization branches and 48 physical validation branches all resolved; 308 optimization branches changed at least one signed motor rate by more than 0.1. The eight batches tested 72 different motor maps and all 12 assigned training releases. The best candidate scored both originally missed training cases while preserving both controls in five of eight rotating batches. The 368 new branches took 341 CPU seconds exclusive of prefix preparation. The 32 full assessment points took 122 CPU seconds and the learned actor used zero candidate rollouts (about 0.43 ms median post-camera CPU decision time).

Do not promote this checkpoint. Completion of one legal stroke and immediate powered reply can teach its movement, but it does not measure whether the same policy remains effective over several different live replies. The next experiment should use actual multi-return credit from continuous physics, with the same expressive direct feedback and protected incumbent. This is a change of target, not another late amplitude or fixed-stroke test.

## Actual practice

TT419's original unmodified TT411 point tapes provide reached body states. Twelve independent source releases contribute one continuously different actual train receipt each, matched by a public camera cue. Six different releases supply a fixed validation family excluded from optimizer fitness. Sources enrich for both originally paid-and-powered and originally missed balls. Both sides of the training split deliberately include later arrivals, not just initial ready poses. Within training, three cases in each of paid/missed × opening/later supply one actual receipt per group per generation. Admission and ordering were frozen before new actions. This is a bounded central family, not a claim of broad placement or universal coverage.

Each training continuation restores the actual full arena, referee and powered opponent, plus the accumulated public optics, body and command reference at that real cue. Native snapshots are training infrastructure only. The learner then issues every new direct action on live camera and encoder measurements. It receives the same incoming physical ball and plays to the actual legal own score plus powered far answer or natural loss. Invalid or censored branches remain separate. Paired zero corrections audit the same optical input, signed reference and real outcome.

Eight generations sample four antithetic pairs of whole feedback maps plus the running mean and last carried champion. The elite sample updates the shrunken mean and spread without differentiating the simulator. A new real legal payment and a powered reply dominate a bounded optical departure-progress term. Loss of an existing legal or powered ball is penalized. Unlike TT83's search over nominal time tapes, TT67's physics-calibrated local shift, or TT405/419's labels for fixed choices, TT431 fits the actual multi-joint feedback map itself with repeated native reward. Those comparisons do not establish that TT431 will generalize.

The same six excluded releases physically validate the best population member each generation. Promotion protects all currently answered and originally answered cases and requires at least one new real powered reply. This validation selects a checkpoint and is not a final holdout. A separately sealed secondary rule, created before any recorded generation outcome, may advance a positive-net candidate with at least two genuinely new answered cases if no protected primary ever advances. It does not change the training schedule. Only the selected unchanged policy is allowed into the 16 untouched paired whole-point exams. Whole points contain all offered receipts and failed far deliveries, not just favorable training-fork opportunities.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt431_reward_feedback seal
python -m scripts.experimental.tt431_secondary_promotion seal
python -m scripts.experimental.tt431_archive_io --cores 2 4
python -m scripts.experimental.tt431_reward_audit
python -m scripts.experimental.tt431_secondary_promotion zero
python -m scripts.experimental.tt431_secondary_promotion trained
python -m scripts.experimental.tt431_secondary_promotion report
```

The serialization adapter stores NumPy elite indices as the identical JSON integers. The initial execution failed only when publishing an otherwise completed first batch, so it reused all 18 saved zero branches and deterministically repeated the one unsaved generation. The original sealed runner and its decision rules were not edited. The eight restorable generation receipts retain all actual native branch events and signed actions, including failures. [Pre-run protocol](protocol.json) · [Secondary rule](secondary-protocol.json) · [Whole-point results](results.json)
