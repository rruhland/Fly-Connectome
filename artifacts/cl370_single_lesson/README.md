# CL370 · One wrist update helps under both hidden rotations

[Protocol](PROTOCOL.md) · [Live observations](../../scripts/continual/lesson_capture.py) · [Learner](../../scripts/continual/single_lesson.py) · [Native trials](../../scripts/continual/single_lesson_trials.py) · [Audit](../../scripts/continual/single_lesson_score.py) · [Scores](results.json) · [Tests](../../tests/test_single_lesson.py)

For each condition, play 24 unadapted CL368 imitation openings with the reactive opponent. Observe a departing ball, then change the next opening on a different launch. Each recipient gets exactly one preceding experience. Its own unmodified history is used separately to teach the next trial. Each 23-pair sequence overlaps and all three use the same starting cards. Every unmodified result reproduced in native physics. The standard setting also reproduced the original CL368 opening traces.

The CL369 augmented kernel has a linear term on the perceived velocity deficit. Fit its 3 by 10 coefficient matrix once on 62 demonstrations. Multiply an observed deficit by that matrix to update the five commanded joint offsets at two times. Use no angle, simulator measurement or reward at inference. After the first shot 22/23 experiences in each condition gave a measurement. Unreadable trials retain frozen behavior. The comparison with CL087 uses the CL319 detector and CL073 impulse geometry, counter-rotating the nominal wrist target. The known-angle control uses privileged information. Both geometry and known-angle controls change the nominal angle while the learned terms modify the reference during approach.

| One lesson | Normal legal / stable | +.11 rad | −.11 rad |
|---|---:|---:|---:|
| Frozen imitation | 19 / 15 | 12 / 8 | 17 / 10 |
| Mean imitation | 19 / 10 | 14 / 10 | 16 / 8 |
| All five joints | 19 / 11 | 21 / 13 | 15 / 10 |
| Reversed | 21 / 13 | 9 / 5 | 12 / 8 |
| Only the learned wrist roll terms | 19 / 15 | 17 / 13 | 20 / 12 |
| Geometric angle estimate | 19 / 15 | 19 / 15 | 17 / 12 |
| Sign at .12 rad | 16 / 11 | 19 / 14 | 17 / 12 |
| Known angle | 19 / 15 | 19 / 14 | 18 / 13 |

Stable means legal unmodified and with ±1 mm vertical perturbations. **Reject the all-joint update.** The wrist-only ablation saved six and lost one under positive rotation, saved three and lost none under negative rotation, and left all standard legal outcomes unchanged. Of the eight net gains, two followed contacted faults, both at negative rotation, and six followed wins. The manually chosen axis matches the imposed rotation. The correction may reduce to a nearly fixed offset for each sign. Replicate against sign-only and shuffled lessons before judging what is learned.

**Reversion costs.** Apply the previous rotated lesson to the next normal shot. Wrist-only still reached 19 legal for either donor rotation, with one saved and one lost each. Stable outcomes fell from 15 to 11 or 13. The all-joint update reached 16 and 16 legal. The geometry estimate reached 18 and 13. A persistent change is consequential even when the latest estimate was accurate. A one-shot effect does not establish retention.

Run `python -m scripts.continual.native_batch lesson_capture 0 1 2`, `python -m scripts.continual.single_lesson`, `python -m scripts.continual.native_batch single_lesson_trials 0 1 2`, then `python -m scripts.continual.single_lesson_score` in the CL161 environment. 72 observed strokes and 1,765 native evaluation branches in 313.65 CPU seconds, excluding scoring. No hardware.
