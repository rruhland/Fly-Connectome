# TT446 · Refresh the predicted contact footprint and outward motion close to the ball

The early TT445 footprint intervention sometimes made a new legal return, but neither of its two exact novel opening scores drew a powered reply. One of those changed physical contact radius little. TT446 asks whether the approaching ball's newer stereo observations and learned late motor authority improve both contact and its useful outward flight, while keeping the existing G5 swing.

## Physical identification and direct use

The fixed practice panel has ten release-distinct historical native G5 receives, five legal and powered controls and five actual misses. All had two measured early-late observations at the prescribed public y thresholds. Every directly measured state, signed prefix and actual physical incoming ball is verified before use. Each phase compares two distinct yaw/elbow/wrist-flex axes with physically enacted opposite normalized increments, plus the exact unmodified control. The two phase thresholds are −1.125 and −1.285 m in **measured current** stereo, not true impact time or an expected interception position.

The model predicts signed footprint offsets using previous nominal visible G5 outcomes and learns separate causal short-horizon action gradients from the newly executed signed cases. It records actual clipped command differences. Outgoing height at y = −.65 m, its clock relative to confirmed optical reversal, and partial visible forward progress each have an availability mask. Measurable outputs are kept on legal and failed trajectories. A missing crossing, an untouched miss and a real far delivery failure are different observations. There are no native contact pose or velocity labels in learning. Native event details in the evidence are solely for exact input and terminal audits.

Only the public current observation, encoder pose/rate and issued reference are available to the direct controller. At the first late cue it can change one normalized bounded joint command. At the further measured inward depth it estimates again using the newer reached camera/body state, including the effects of any first correction. Expected movement improves an outlying footprint or a weak observable departure toward examples that actually scored. An in-band healthy prediction, weak physical support or a retired outward ball leaves G5 in control. The fallback is not a fixed stroke: it remains the continuously observed G5 model. No phase sets a future trajectory or samples hypothetical candidates at runtime.

Records keep legal own returns **and** actual powered far replies. After fitting, the independent all-natural 16-point compact exam checks the original and sole learned controller on common assigned measured starts with no teacher or updates. The shared-prefix runner saves redundant physics until issued signed commands differ, then both points naturally continue independently. Later changed arrivals are not counted as matched saves.

## What actually happened

The 100 measured branches comprise 40 signed pairs and 20 unmodified controls. All issued signed alternatives materially changed the physical controls and none ran to the cap. Each phase yielded 20 paired signed footprints and 14 paired visible crossing heights. Across both phases nine signed contrasts changed the legal outcome and eight changed the powered outcome. At −1.125 m, two previously missed inputs acquired a legal and powered return: `11189/8` with either negative yaw or negative elbow, and `8885/0` with negative elbow. Starting only at −1.285 m gave no new powered returns. On the identical `11189/8` input, delayed negative elbow made nearly the same measured footprint (within 0.4 mm) as the earlier paid-and-answered elbow, and even scored, but the outward flight was 33 mm lower at y = −.65 m and did not draw a powered reply. Corrections also removed real existing powered returns on `8613/6` and `5397/0`.

Across distinct training releases, the earlier response model got the sign of all six powered flips, but these came from just four releases and the model did not establish reliable magnitudes or abstention. For the same early phase, it got signs for merely 5/10 nontrivial outgoing height differences and 2/12 partial-travel differences. At the later cue it got 1/7 outgoing height difference signs and neither of the two powered flips. These leave-one-release-out estimates grade the sampled action response, not game transfer.

The learned controller **did not improve full games**. Its compact assessment differed on 260 actual signed actuator clocks. It used both optical decisions on all 57 delivered receipts, and on 47 meaningfully revised the chosen increment. Thirty-three of those 47 were later receives, not openings. On strict paired inputs all 16 openings still agreed (12 paid-and-answered, 4 missed), as did the only two shared later receipts with identical preceding signed actions. Therefore the two longer points do not demonstrate a new exact held return. The 19 fewer own returns reflect divergent trajectories after the preceding control changes, not 19 identical balls newly missed.

| Native complete point measure | Original G5 | Late correction |
| --- | ---: | ---: |
| Own legal returns | 62 | 43 |
| Own returns followed by a real powered reply | 62 | 41 |
| Typical point (median) | 1.5 | 1 |
| Points with zero own returns | 4/16 | 4/16 |
| Points with at least five / at least ten | 5 / 2 | 4 / 0 |
| Far legal deliveries, including openings | 78 | 57 |
| Learner untouched / touched fault | 3 / 13 | 2 / 12 |
| Far eligible delivery failures | 0 | 2 |
| Opponent requests without a feed opportunity | 12 | 10 |
| Actual in-game seconds, sum | 129.23 | 96.18 |

In sealed release order, G5 totals were `17, 0, 2, 1, 0, 10, 1, 0, 0, 1, 8, 2, 9, 3, 1, 7`; the learned totals were `5, 0, 9, 1, 0, 9, 1, 0, 0, 1, 1, 2, 4, 4, 1, 5`. There were two improved, five shortened and nine tied points. The paired mean change was −1.19 own returns (matched-release resampling interval −3.19 to +0.69). Acquisition took 150.12 CPU seconds and the paired full-point assessment took 195.46 CPU seconds.

Keep the real contrast bank; do not deploy this controller or tune another footprint threshold on these outcomes. A distinct next lever is to learn how much *effective direct-action time* is left on the incoming observation, keeping empirical action–powered reward separate from the optical footprint. The same reached input and almost the same footprint can produce different outward behavior when engagement starts later. Such a learner would have to execute before the usable body-response window closes, preserve the original action where matched experience does not support a powered improvement, and actually pay across more than one new arrival. A better predicted or attained footprint is not the success label.

`public-contrasts.json.gz` is the camera/encoder and actual issued-action experience bank for reuse. It includes all 40 signs-paired comparisons, their unmodified controls, masked optical outcomes and official legal/powered labels, without native body/ball fields or physical audit events. Source identifiers are grouping metadata only. `matched-branches.json.gz` adds the same-receipt proof hashes and isolated native audit events. `held-physical.json.gz` contains every complete point, actual corrected clocks, role event/placement/control tapes and CPU. `results.json` gives the public response audit, exact-flight comparison, scored pair details and coverage.

## Replay

Use the repository's single-thread MuJoCo runtime and run `python -m scripts.experimental.tt446_late_footprint acquire --cores 2 4`, then `python -m scripts.experimental.tt446_archive_fit` and `python -m scripts.experimental.tt446_late_footprint play --cores 2`. The fit entrypoint preserves integer counts for NumPy boolean authority observations without changing the frozen physical runner or recomputing any measured branch. `python -m scripts.experimental.tt446_late_report` grades the exact native branches, complete points, and separately measured rate/footprint outcomes. If evidence is too thin to execute the physical-direction fit, `play` abstains without changing the assessed roster.
