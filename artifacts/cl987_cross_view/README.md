# CL987 · Learning from an empty view between drops

[Protocol](PROTOCOL.md) · [Learner and simulation](../../scripts/continual/cross_view.py) · [Reconstruction](../../scripts/continual/cross_view_score.py) · [Results](results.json)

**The first drop after a change reached two consecutive active hits in five of eight cases vs zero without transferring a correction through the pause.** The comparison without transfer caught up on the following drops. [CL988](../cl988_one_lesson/README.md) shows how far a single outcome and subsequent camera observations could go.

During a pause the wrist recognizes the blade, even when the external view is new. Pair the inferred correction with the new external scene. Later the grip and wrist camera can turn together. The wrist image may look familiar even as the required correction changes. If the external view can still recognize the scene, it can estimate how far the blade turned. Use that information before another ball arrives.

At every setup the learner sees five empty frames per camera. Transfer corrections using [CL982](../cl982_grip_pivot/README.md) wrist appearance changes and [CL971](../cl971_drift_scene/README.md) registered orientation differences. An observed flight supplies the next label from optical drift corrected for incoming motion and the actual preparation. In its absence, keep an estimate from one camera for a later match on the other. Permit one such intermediate step. Prefer a registered external scene when available. No camera settings, schedule or simulator angles enter this choice.

| Calibration over 36 drops | Active through contact 3 / 4 | Active hits | Median longest | Mean absolute tilt |
|---|---:|---:|---:|---:|
| Both cameras with intermediate observations | 25 / 17 | 92 | 2 | .56° |
| Both cameras with flight labels only | 20 / 15 | 85 | 2 | .93° |
| Earliest matched wrist lesson | 16 / 10 | 65 | 1 | 1.22° |
| Latest matched wrist lesson | 18 / 12 | 75 | 2 | 1.18° |
| Fixed wrist prior | 15 / 12 | 75 | 1 | 1.17° |

Four histories, with one cold start, two held descents and eight further drops each. Two-second time limit. All five controllers missed the same five activations and had two successful cold starts out of four. The passive opening earns nothing. Success requires active second and third contacts. No premature or held play. Of the 36 drops, the two-camera learner used the fixed estimate four times, a direct wrist match 16 times, a direct external match eight times and an indirect external match eight times. No evidence here for indirect transfer in the reverse direction.

- On eight immediate changes after a pause, tilt error fell from 2.46° to .69°. Five successes gained, none displaced. Active hits 17 vs five, still nine extra after removing the best gain.
- On 16 subsequent wrist matches both two-camera learners scored 12 pairs. Using the intermediate view cost five hits on this subset. On 98739 the arm missed activation on returning to the original setup. The old wrist estimate then contaminated the reference for 98741. Its predicted angle missed by 2.32°. A transfer can propagate a mistake.
- On eight immediate restores, six pairs and 20 hits vs four pairs and 12 hits with the latest wrist lesson. Both two-camera learners scored identically. Across the whole panel the extra hits from the intermediate observation by history were 3, 0, 0, 4. Excluding the best individual gain left four extra hits.
- On .74 the two-camera learner with intermediate observations reached 12 pairs vs ten without and on .83 it reached 13 vs ten. Matched measured motion over 42.63 seconds each had 14.50 vs 14.61 reversals/s, 2.42 vs 2.49 rapid turns/s and median jerk/speed 627 vs 642. Full measured rapid turns/s 2.41 vs 2.53. Median excursion on common stops .058° vs .062°.

The simulated wrist rotates in the gripper frame around the nominal center throughout play. Actual inertia and geometry of the motors do not change. This deliberately provides linked external views despite changes to optics. The learned [CL985](../cl985_roll_gap/README.md) roll response, assisted preparation and two simulated cameras are common to all controllers. This does not establish unassisted operation or real-camera readiness.

With CL985 dependencies run `python -m scripts.continual.native_batch cross_view 0 1 2 3` then `python -m scripts.continual.cross_view_score`. Reconstruct images, the source of each signed correction, each controller history, motion and contacts. Share identical quantized preparations only for the same release. 590.02 Python CPU seconds for successful generation and replay excluding Node.
