# TT531 · Does a separate impact-space servo have a dependable target?

**Don't build a servo whose goal is the average successful teacher impact.** A small readout can predict its blade orientation and linear velocity well before contact. Nevertheless, approaching that target is a weak discriminator between actually legal and failed movements on exactly the same received ball, even when the evaluator knows what blade motion each movement really attained. No simulator was initialized and no pupil was deployed.

## The alternative to another joint residual

A new actor could separate two skills. One learns motions that put the paddle in a broad, rewarded collision region. The other learns the arm's constrained position, orientation and velocity feedback from free-space motor probes. The first asks for a **region of usable achieved impacts**, not a particular person's joint decision, and the second emits the present motor command from optical and body feedback. There is no saved motion suffix, near-side search, teacher at deployment, or backpropagation.

The inexpensive falsifier was to give that actor an easier problem than real play. Could a small map from a preimpact optical cue to a plausible achieved impact identify the better branch *given the impact each already achieved*? If it could not, better independent motor identification or tighter servo tracking would not address the immediate problem. TT454 and TT495 modeled departure given observed or predicted body motion. TT475 applied learned signed corrections to an existing direct stroke. TT480 copied teacher-specific joint displacement and velocity six controls ahead and inverted it. TT531 instead asks whether a low-dimensional desired blade outcome is both knowable sufficiently early and good enough to servo toward. The ready-state problem is excluded by TT529's separate analysis, not re-estimated here.

## Predictability is not usefulness

Train on all 12 TT476 teacher releases, keeping each entire release out in turn. There are 1,210 physically paid contacts and 95 with measured incoming lateral offset above .17 m. Each release has equal influence in fitting and the primary error, rather than a 250-return run outweighing many whole starts. The input is six current stereo ball fields, sampled at the first available inward optical packet beyond the stated y threshold. No time to contact, joint action, released ball state or native event field is an input. The target comprises achieved blade yaw and pitch and center velocity sideways, forward and vertically, in the horizontal incoming ball frame. Angles are in degrees and speeds in m/s below.

| Whole-release-out test | Cue lead, median | Yaw | Pitch | Side speed | Forward speed | Vertical speed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit a constant | 16.4 clocks | 3.56° | 5.59° | .400 | .201 | .250 |
| Early quadratic, exact-event-aligned proxy | 16.4 clocks | 2.65° | 5.49° | .344 | .181 | .276 |
| Later quadratic, exact-event-aligned proxy | 7.5 clocks | 2.64° | 4.67° | .365 | .160 | .238 |
| Early quadratic, public interval proxy | 16.4 clocks | 2.45° | 6.41° | .341 | .160 | .243 |

“Exact-event-aligned” uses the offline native receipt/collision timestamps to identify which *encoder samples* are the attained target. Paddle pose is the TT395 optical calibration of these encoder samples, and speed is a backward difference. The other target estimates the face passage from optical pixels and encoder data around the acquired contact, with native receipts used only to delimit factual paid deliveries. Both target variants are retrospective and optimistic about when the actual collision geometry is available. The absolute passage-time discrepancy of the public proxy is at most one clock in 90% of teacher receipts. Paddle-center error relative to the simulator's racket marker has a median of 12.4 mm and 90th percentile of 20.4 mm in the early alignment. These are limitations of the measurement, not an arm fault or a prediction input. The teacher contacts cluster in y, with 10th-to-90th percentile blade-center y from −1.625 to −1.565 m. This does not establish a larger operational workspace.

On the independently reached TT527 touched receipts, eventual legal awards are retrospectively correlated with the full teacher-style target distance (AUC .704 for 131 TT503 touches, .686 for 137 shadow touches). This is not predictive from the cue alone because the score also uses the actual later blade geometry. Two TT503 untouched receipts do not receive fabricated geometry. No-feed is not a faulty receipt. These associations may be useful for inspection, but the paired comparisons adjudicate whether the score can choose between alternative movements at common input.

| Same actually delivered ball, legal-vs-fault attained branches | Full target distance | Face only | Radial distance alone |
| --- | ---: | ---: | ---: |
| Archived TT495, 20 informative receipt groups | 42/75 | 39/75 | 62/75, optical proxy |
| TT516 TT503, 22 informative receipt groups | 33/50 | 31/50 | 35/50, native at contact |
| Same TT516 mixed groups, optical proxy | 22/50 | 23/50 | 28/50 |

Pair counts are not independent releases. Several pairs may share the same physical control. The JSON retains individual groups and a release-cluster resampling interval on equally weighted release means. An archive supplies the physically attained outcomes independently of the target fit. No signed candidate is credited without a genuine own legal return, including unanswered winners. TT516 uses the native contact/paddle geometry only as a favorable diagnostic of attained position and velocity. No deployed observation can see it. TT495 uses an optically estimated passage, not simulator contact labels for the body geometry. Neither dataset compares different downstream arrivals as though they were the same ball. These are local perturbation families, so failure to identify their winner does not prove that no robust target exists. It does rule out investing motion-control work on this particular mean target as a promising criterion by itself.

The narrow next test for a new motor skill is **outcome-defined tolerance**. Obtain several legal, powered movements for a small, physically varied lateral family, then perturb the independent coupled approach/pose-velocity command enough to span the measured encoder/camera variability. If the region retains legal returns and the *next* genuinely delivered receive, train the shared feedback in that tolerated region from current public observations. Avoid transferring a precise mean contact or rewarding a small proxy gap. Existing TT468/472 contracted a gap without improving typical rallies, and later TT525 found that better measured outbound margin did not identify useful signed changes. TT529/533 are accounting separately for real outcomes from a stronger coupled intervention, not evidence that TT531's readout should be deployed.

## Reproduce

Run `PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m scripts.experimental.tt531_impact_contract`. This only reads saved files. [Analysis and source hashes](analysis.json) · [Teacher assay](../tt476_teacher_capacity/README.md) · [Current physical contrasts](../tt516_recurring_error/README.md) · [Prior impact contrasts](../tt495_signed_contact/README.md)
