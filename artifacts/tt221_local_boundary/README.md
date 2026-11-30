# Prospective local motor experiment with occlusion-tolerant credit

Optical motor credit learned a different action and gained four returns in the chronological practice stream, but that gain did not transfer. On eight frozen complete points the optical learner returned 32 balls, the reward-only learner 35, and ordinary stock 40. Both learners kept the original centered arm and ordinary continuously randomized, physically reactive opponent unchanged. No controller was promoted.

## Motivation and preflight

TT215 observed many more actual action effects using separate ball trajectories before and after short camera occlusions. But only two of those 23 well-observed pairs changed real payment, and both spoiled stock successes. Wider observational data cannot supply controlled weak-offer gradients by itself. TT208 also produced only one material optical difference among six differentiated matched actions. This study replaces a globally accumulating residual with independent local treatment means from deliberately balanced practice. [TT215](../tt215_local_effect_support/README.md) · [TT208](../tt208_single_stream/README.md)

The two signed motor directions come from the stock model's instantaneous own-encoder Jacobian. One steers paddle face yaw with supporting lateral movement. The other lifts face pitch and supports the forward/upward swing. A small ridge keeps both from using singular encoder directions, and a common smooth rate envelope adds each as a direct joint command. Normal position, root slew limits, gripper and actuator torques do not change. In 280 archived actual decision ticks the two bounded directions had scaled median action projections of 1.136 in yaw and .270 in lift, with median absolute cosine .262. Historical alternatives demonstrably achieved variation along both geometric channels during those same receives. These are actuator authority checks, not prediction of a score.

Both 60 Hz half-phases of the saved 120 Hz actual TT75 stereo traces passed the preflight. A slightly longer arc-fit window recovered 46 of 47 real contacts with no false detections on nine no-touch arms, including both arms of all 23 signed comparisons. Median paired vector error was .034–.038 m/s and every paired optical vector pointed in the same half-space as independently archived native changes. The practice tap can render one extra stereo measurement on an odd command clock after the actor admits an attempt. Its post-contact measurements do not feed the controller's original observation stream. The ordinary held actor needs no extra images. [Read-only preflight](inventory.json)

## Chronological equal-dose trial

Both conditions start with the same frozen trained ordinary body controller and an empty local table. There are 44 new complete practice points per condition with fresh ordinary opponent seeds and no restart. The roster is intentionally rich in formerly weak and paid low launches, with routine controls. Historical labels choose this practice mix only. Observable inbound lateral movement chooses one of two cells. An established robust stock plan protects that flight. If no robust plan exists at the eligible early decision, each actor may perturb at most one approach in each actual point. Any newly reliable stock plan shuts the perturbation off. Each four-opportunity randomized block explores both signs of both directions. The fifth admitted opportunity may use the best previous supported local action. These exploitation outcomes are not slipped into the randomized estimate.

Each actor updates only after the actual point ends. Both receive the measured actual legal-return reward and an actual answered-return increment. The comparison arm has no access to optical credit in choosing a treatment. The signed arm also uses the observed movement relative to prior release-disjoint paid departures. Unknown optical response does not count as a physical loss or as zero movement. A candidate licensed for held play must have physically executed and earned an actual legal and answered stroke in prior practice. All paired common-root or matched-reward comparisons are computed by the reporter, never given to the learner.

The sealed first stage is 18 full points per arm. The physical authority, observation and routine controls must pass before the remaining 26. Only adequate signed physical evidence in both cells, actual prior legal-and-answered acquisitions, visible misses and preserved routine qualify a fixed actor. The three-arm held comparison is eight entirely unfiltered release-disjoint complete points, fixed before training. A real answered improvement on an exactly common incoming, whole-point advantage and an independent native CAD replay are all needed before making a retained-gain claim. [Sealed protocol and all release hashes](protocol.json)

## What actually changed

The 18-point pilot passed with nine different-from-baseline approaches and eight observable randomized outcomes in each stream. All 18 inter-arm command tapes were identical. Both learners completed all 44 practice points. Their 23 actually issued randomized trials contained 20 public outcomes, including 13 observed misses, in each condition. A separate receipt audit reconstructed every chronological update and checked all 28 admitted pairs' immediate predecision stereo history, measured encoder cue and identical physical history. The median outgoing-velocity error over 32 observable native contact records was .166 m/s. Actually issued residuals were .0567–.0969 RMS in normalized joint command. [Pilot receipt](pilot-18.json) · [All practice tapes](practice.json.gz) · [Independent receipt audit](practice-audit.json) · [Final local tables](frozen.json)

The rank change had a direct cause. Through point 32 each sign of right yaw had earned one legal and answered return and one miss. The reward-only fit tied those options. The miss under yaw− still moved the ball toward the optically registered paid departure (progress .678), while yaw+'s observed miss was a visibly unbroken flight (progress zero). The signed learner preferred yaw−. The two independent streams eventually executed different controls on two points, turning whole-point totals of 173 into 177. On 7544, five pre-contact controls changed on the sixth shared incoming and the point went from six to seven returns. On 6458, the new control started at clock 266 on the third shared incoming and three returns became six. In both cases **both arms already returned the same targeted ball and received a real reply**. The different later returns do not demonstrate a new answer to the treated incoming.

## Held whole points

| Release | Ordinary stock | Reward-only local | Optical-credit local |
| --- | ---: | ---: | ---: |
| 13131 | 1 | 1 | 1 |
| 13261 | 6 | 6 | 7 |
| 2797 | 0 | 0 | 0 |
| 8126 | 0 | 0 | 0 |
| 5153 | 1 | 1 | 1 |
| 8886 | 11 | 11 | 7 |
| 13621 | 10 | 5 | 5 |
| 3156 | 11 | 11 | 11 |
| **All eight** | **40** | **35** | **32** |

On 13261 the optical action changed the next opponent answer and earned one additional return. It was not a rescue on a common incoming. On 8886 the corresponding yaw action led to four fewer returns than both controls. On 13621 both learned actors used the same local left-lift action and lost five returns to stock. Across all eight points there was **no legal-and-answered rescue on an exactly common incoming**. The extra sensory information measured real movements but did not reliably teach a better receiving action. The adopted credit measured the current departure, not the value of the opponent answer it would induce. These data do not justify collecting more of the same two-direction intervention or making it an ordinary learner default. [All 24 complete physical assessment tapes](held.json.gz)

An independent command-only replay checked every arm of the two changed practice points and six changed assessment points. It reproduced native event and actual opponent placement receipts exactly, including the pre-action common event prefixes. Across 116,427 articulated CAD solver samples it found no penetration. This validates the measured outcomes, not an improvement claim. [Independent native replay](changed-replay.json)

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m pytest -q tests/test_tt215_local_effect_support.py tests/test_tt221_local_boundary.py
python -m scripts.experimental.tt221_local_boundary run
python -m scripts.experimental.tt221_report
python -m scripts.experimental.tt221_verify_receipts
```

The checked-in protocol is immutable. A pending actual point cannot be silently repeated after an interruption. Assessment and independent mechanical verification are admitted by measured results.
