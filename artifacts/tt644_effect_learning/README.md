# Learning a joint adjustment from differences in outgoing flight

**Stop this rule.** The contextual update scored 148 nominal returns on 178 transfer arrivals, equal to the unchanged commands. Six gains were offset by six losses. A constant correction earned 152 and shuffled effect labels earned 150. No physical promotion.

| Controller | Predicted returns | Gains | Losses | Mean landing error, m |
|---|---:|---:|---:|---:|
| Original commands | 148 | 0 | 0 | 0.551 |
| Contextual adjustment | 148 | 6 | 6 | 0.560 |
| Constant adjustment | 152 | 4 | 0 | 0.553 |
| Shuffled effects | 150 | 7 | 5 | 0.558 |

The training set contains all 148 TT568 opportunities. For each we tried positive and negative rate changes on five joints, four commands each, around the learner's own motor sequence. Predicted separation velocity and position give a rough landing location. These paired effects supply two linear equations per shot mapping a public observation to a corrective five-joint movement. The 124 real successes set a robust aim point and penalize movement of a successful landing. For 23 failures with a predicted separation, the correction aims toward the median successful landing. One failure without an exit lacks a direction. This method needs no teacher movement or backpropagation.

The ten alternatives could fix 14/24 practice failures in hindsight. At least one alternative failed on 43/124 real practice successes, including any false alarms of the model. Training took 29.6 CPU seconds for 1,628 nominal labels plus 0.02 seconds to solve the regression. Transfer grading took 16.7 CPU seconds. We penalize a missing exit by 3 m. Scores are retrospective with the original pupil rates supplied after the intervention. In real play the learner reacts to the changed joint and ball observations. Four of the six predicted gains were on actual faults. The other two reversed false alarms. The field `actual_fault_repairs` counts predicted gains on actual faults only.

[Protocol](protocol.json) · [Fit](fit.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt644_transfer.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt644_effect_learning "$i" & done
wait
# On a clean rebuild run tt644_transfer fit once before transfer.
for i in 0 1 2 3; do python -m scripts.experimental.tt644_transfer "$i" & done
wait
python -m scripts.experimental.tt644_report
```
