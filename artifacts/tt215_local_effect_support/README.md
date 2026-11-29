# Local motor effects were observable, but not predictable here

A camera-only fit recovered both sides of 23 actual same-incoming motor comparisons from the finished TT75 whole games. The previous short-gap reader recovered seven. The additional evidence did not justify training a local joint correction. Only two matched pairs involved a missed return, and both were ordinary successes damaged by the alternate action. Even after restoring their outcome measurements, estimates conditioned on the incoming ball did not beat predicting zero effect on held releases. No new physical trial, learner update, or benchmark return was generated.

## Why localization made sense, and what was already tried

TT203's same antithetic motor direction moved the public paid-direction teaching signal by −.0434 on the right-wing trial 12116 and by +.0195 on left-wing trial 15035. Independent native grading agrees on both signs. Averaging direction zero across all four TT203 contexts nearly cancels the signal. Across all three directions, only 4 of 12 paired perturbations from 3 releases give both observable deflections and a material signed effect by the prior TT203 criterion. The later TT208 chronological practice streams add six actually differentiated, common-incoming attempts with at least four active pre-contact controls on both sides. Only four had an echo on both sides, and only one changed the echo by at least .017. This overlap is an observer's comparison after the fact, not an extra probe available to an online learner. [TT203 measurements](../tt203_public_effect/README.md) · [TT208 experience ledger](../tt208_single_stream/README.md)

TT40 already implemented the proposed direct method with locally weighted signed optical action-to-departure effects, a damped inverse, and a rank-one update from its own missed stroke. It improved an exact repeat after observing a miss, but its release-held departure prediction lost to zero change and its cold physical course lost a legal return. Its eleven optical pairs came from four releases. TT171 established 18 independent paid-versus-failed same-body continuations in 1,168 archived points, all already contacted. Its held conditional first-command fit lost to both pooled and paid-only models. Those matching whole programmes are valuable, but they neither give repeated independent directions per state nor certify a signed effect of the first differing command. TT162's identifiable encoder response before impact is an actuator-to-paddle derivative, not a ball-departure derivative. [TT40 inverse and own miss](../tt40-contact-effect/README.md) · [TT171 held first-command comparison](../tt171_contrastive_motor/README.md) · [TT162 measured motor motion](../tt162_causal_gap/README.md)

## Separating the missing measurement from the missing skill

The two completed TT75 forward-only arms used the same body, starting rows and normal continuously randomized opponent, but their independent forward model occasionally selected a different real motor programme. Across the 32 first opponent offers, 28 had the exact same actual far strike, near bounce, issued commands and event history until the first differing pre-contact command. The measured encoder, reference and photon prefix also matched at the root. Twenty-one pairs both paid, five neither paid and two changed payment. These are contrasts between whole policies from the same root, not independent probes of one axis.

Near the paddle, the ball is often hidden from the normal stereo cameras. Release 4317 had measured gaps of 100 and 83 ms on its two arms. Release 5212 had gaps of 58 and 117 ms. Each still had enough separately visible positions on either side. The new bounded fit estimates separate gravity-adjusted pre/post lines with at least six RGB points each, requires them to meet within 16 mm across at most 135 ms, and requires the meeting point to be near the encoder-derived own paddle. It rejects unbroken flight and poor fits. No true impact time, velocity, location or payoff selects the window. Once the post observations arrive, it returns their availability time together with a signed public departure estimate. This retrospective teaching signal is not a way to see through the paddle at decision time.

| Same locked TT75 receipt set | Prior short-gap reader | Censored two-leg fit |
| --- | ---: | ---: |
| Real paddle contacts identified | 19 / 47 | 46 / 47 |
| False fitted deflections on 9 no-contact arms | 0 | 0 |
| Both departures identified in a pair | 7 | 23 |
| Pairs that changed real payoff | 0 | 2 |
| Median outgoing vector error on complete pairs | .155 m/s | .134 m/s |
| Median signed vector-difference error | .230 m/s | .026 m/s |

All 23 censored pair differences agree with independently stored native differences by positive vector projection. The new optical estimate is not only selecting among all apparently plausible contacts. It observes two large actual effects in the matched losing comparisons. The changed arm moved release 4317's departure −5.85 m/s forward and −4.37 m/s up. On 5212 the corresponding changes were −1.24 and −6.85 m/s. Both arms in both pairs touched the ball. Neither represents a new rescue. Native values only grade the recorded results after the fit. [Exact per-release measurements and input hashes](inventory.json)

## Predictive gate and next experiment

Using the 23 censored pairs with whole releases withheld, an ordinary-context kernel ridge on the integrated issued direct joint changes has mean and median vector errors of 1.375 and .606 m/s. Zero change has errors of 1.022 and .391 m/s. The command model points in the correct half-space on 11 of 23 and neither of the two changed-payoff pairs. A second representation models normal closing speed at the optical patch from actual **attained pre-impact** encoders and stock geometry. Its fitted vectors point the right way on both failed alternatives, but also lose to zero overall. Moreover, attainment at the retrospectively observed contact phase is not known when early control is chosen. It cannot qualify a policy. An inflated context-neighborhood count of ordinary successful contacts does not put actual weak or failed motor contrasts into those neighborhoods.

Do not run a new globally or locally fitted residual on the back of more ordinary successes. A materially different next test would collect a narrow, prospective **boundary** dataset, not estimate another five-axis derivative from positive examples. Define two release-disjoint families of naturally encountered weak offers by publicly measured inbound context, stratify by the stock score prospect before choice, protect a robust ordinary plan, and independently randomize which of two materially different bounded motor directions is tried at each eligible real opportunity in one chronological practice arena. The new observer can classify whether that direction caused a forward visible departure, a backward/down departure, or an unobservable outcome. Require support in both direction bins in each family and examine whether the contrast changes on a held family or presentation rather than absorbing reliable behavior into a global update. This is a data requirement, not evidence that the boundary is controllable, and no worker was booked for it.

## Reproduce

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt215_local_effect_support
python -m pytest -q tests/test_tt215_local_effect_support.py
```

The audit initializes the ordinary body model only for forward kinematics of stored encoder samples. It never advances a game, issues an action, draws an opponent shot or renders a camera.
