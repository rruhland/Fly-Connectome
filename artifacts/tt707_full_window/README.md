# Is there room for uncertainty checks to improve action ranking?

**Only 5.3 percentage points remain across all informative games.** Using the signed commands actually issued, the nominal evaluator ranked a successful intervention ahead of a failure 94.7% of the time, averaging each game equally. The required improvement was eight percentage points. Looking only at similarly scored actions leaves more room but too few games. Stop before adding the extra ball and spin conditions.

| Same initial ball and arm | Native success vs failure pairs | Distinct informative games | Mean correct ordering |
|---|---:|---:|---:|
| All | 1,134 | 39 | 94.7% |
| Same nominal legality and cost within 1 | 102 | 17 | 77.4% |

The second comparison needed at least 20 games. The result leaves open whether uncertainty training can improve a motor policy. It does show that the ordinary model already ranks most actual command sequences correctly. The learner still has to generate such commands from its observations. It cannot know the future feedback tape.

The [TT706 shortcut](../tt706_uncertainty_room/README.md) reproduced 138 of 148 earlier nominal grades. Restoring all 24 prior observations reproduced 148/148 with cost errors below 1e−8. We then reissued all 64 TT573 signed prefixes with live camera and encoder tracking and checked exact camera, encoder, reference, prior encoder, signed prefix digest and event prefix at the cue. Attach the fourteen saved public observations to each intervention's first eleven observations through cue +10. All 832 interventions had the same starting observation as their own group's original and the same actual incoming flight. Their later actions serve only for retrospective model assessment.

Reconstruction cost 222.7 CPU seconds. The nominal comparisons cost 29.2 CPU seconds including 4.3 for parity. No new qualification starts.

[Protocol](protocol.json) · [Results and file hashes](summary.json) · [Implementation](../../scripts/experimental/tt707_full_window.py)

```bash
m=scripts.experimental.tt707_full_window
python -m "$m" design
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```
