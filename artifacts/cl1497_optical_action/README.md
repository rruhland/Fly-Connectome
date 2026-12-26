# CL1497 · One fault identified a changed racket in complete games

[Protocol](PROTOCOL.md) · [Controller and native trials](../../scripts/continual/optical_action.py) · [Scoring](../../scripts/continual/optical_action_score.py) · [Results](results.json) · [Tests](../../tests/test_optical_action.py)

**The controller recognized the weaker response, then lost all five remaining openings on it.** It used a visible rebound on the first failed shot to move its probability of weaker response from .002 to .938. The next five estimates stayed above .99. Switching to the appropriate practiced movement supplied no legal return on those five. The second motor needs better coverage.

## Test

Keep [CL909](../cl909_intercept_games/README.md) direct joint actions with its calibrated optical forecast, optical revision and evolving gain. Retrieve one of [CL1493](../cl1493_interactive_credit/README.md)'s two practiced banks and use the [CL1481](../cl1481_approach_width/README.md) wider rate transition. Use ordinary command delivery in complete play. CL1493 used two extra ticks and held the initial cue fixed for its isolated interventions. Its offline teacher changed the normal response from 1.89 to 1.527, the latter estimated on [CL882](../cl882_impact_recall/README.md) development records. No teacher, material switch signal or simulated contact data in this controller.

Each role carries its own optical gain and measurement history through 12 familiar CL909 starts. Only the evaluator sets near-racket damping at launch, with three stock games, six medium and three restored. Keep native physics and the same reactive partner implementation. Every game ends with an actual arm fault. A new serve adds zero and preserves the previous count. There were zero opponent misses here. These 48 games do not constitute a qualification roster.

| Bank choice | Original → weaker → restored totals | Total | Median | Immediate faults | Best | Readable impulses / previous cues |
|---|---|---:|---:|---:|---:|---:|
| Use learned response | 15 → 0 → 18 | 33 | .5 | 6 | 12 | 41/44 |
| Always original | 15 → 0 → 13 | 28 | .5 | 6 | 12 | 36/39 |
| Always alternative | 9 → 1 → 6 | 16 | 1 | 5 | 6 | 23/27 |
| Reversed after observing | 11 → 1 → 7 | 19 | 1 | 5 | 6 | 25/30 |

Read up to 60 processed ball packets and corresponding encoders from the preceding cue, stopping at the end of that point or the next cue. Use the [CL319](../../scripts/continual/contact_gain.py) estimate of the jump along the measured normal divided by closing speed. A single visible impulse can update the belief at the next cue. A two-state filter allows a .15 transition probability between observations with a .11 spread and .01 likelihood floor. Missing evidence retains the previous belief. The initial probability of the second bank is .1. Choose the more probable bank throughout a stroke. These are design assumptions. The new update uses the physical observation from either outcome without receiving the terminal label.

Across the four runs, 125 of 140 previous cues with a later decision supplied a reading. The four final attempts have no next cue. Of the adaptive player's 41 readings, 33 followed wins and eight followed losses. The nearer of the two physical anchors agreed with the simulated response on 39/41, including all six medium faults. The sole medium win by either fixed bank came on the first game after the change. The online player had seen no evidence from this new condition yet.

## Where the gain came from

Against the original bank, the full five-return advantage came from the first restored game, 5663. Both players returned its opening with different motions. The learner had retained a high probability of the weaker response. Its first movement matched the always-alternative controller. A visible impulse ratio of 1.901 cut that probability to .068. At tick 172, with identical observations through that read, choosing the original motion earned a second reply that the alternative missed. Final scores were seven adaptive, one alternative and two original. The extra later returns include different incoming shots. Removing this one game erased the whole gain vs original. A simple alternative-first opening rule remains an unresolved explanation. Restoration on the last two games tied original at 8 and 3, despite one misclassified physical measurement. No evidence of better median or acquisition of a new skill. **Reject promotion.**

Mean measured reversals per approach and per recovery were 2.73 and 8.38 adaptive, 2.53 and 8.97 original, 4.25 and 11.13 alternative. Whole-game measured RMS speed averaged 2.11, 2.04 and 2.09 rad/s. Jerk per speed was 1,153, 1,153 and 1,164 s⁻². Game lengths and opponent actions differ. These comparisons cannot establish improved motion quality.

Public reissue reconstructed choices, all references, body and camera histories consumed by each movement, and issued commands. A second native replay checked measured joints, events, placement and independent referee counts. [CL1498](../cl1498_impact_speed/README.md) challenges the training velocity constraint and [CL1500](../cl1500_impact_gap/README.md) checks what the arm delivered at contact.

With all dependencies and the native EGL environment, regenerate in a disposable checkout with only this study's generated results absent. Four CPU slots and one numerical thread per job. Study, replay and scoring recorded 541.39 CPU seconds excluding some subprocess costs.

```sh
python -m scripts.continual.native_batch optical_action 0 1 2 3
python -m scripts.continual.native_batch optical_action 4 5 6 7
python -m scripts.continual.optical_action_score
python -m pytest -q tests/test_optical_action.py
```
