# Does practice across several finishes teach a better preparation?

**Prefer the comparison with the actual deployed finish.** It rescued six of eight failures, preserved eight of eight earlier successes, and earned 12 of the following 14 returns. Requiring the teacher to improve the combined number of successful finishes produced worse transfer here. All 20 changes from stock passed signed native replay and clearance checks.

| Training rule | Teacher prefixes used | Legal | Saved | Lost | Answered | Following legal |
|---|---:|---:|---:|---:|---:|---:|
| Original TT553 | | 8 | 0 | 0 | 8 | 8/8 |
| All three finishes | 20 | 11 | 5 | 2 | 11 | 9/11 |
| TT553 finish only | 16 | 14 | 6 | 0 | 14 | 12/14 |
| Always imitate | 59 | 13 | 6 | 1 | 13 | 9/13 |

At the public cue the controller predicts ten reference displacements from the current encoders, prior encoder sample, current tracking error and ball observation. A local linear prediction from 1,210 earlier paid teacher movements provides the prior. During practice, recursive kernel least squares adds a residual after each comparison. Both earned rules retain the student trajectory whenever the teacher fails to increase completions. Live commands mix equal parts TT553 and the attainable rate toward the predicted reference. After ten controls TT553 finishes unassisted.

These are the sixteen earlier TT565 assignments also used in TT629, disjoint from the TT634 fit but already examined in earlier research. The mix of successes and failures was deliberately balanced. Two different parents used the same measured release with different actual arrivals. Estimates from this panel cannot establish a natural success rate. Training took 4.2 CPU seconds after collecting the TT634 practice and earlier demonstrations, the native branches 114 seconds and reissue 68 seconds. Proceed to full historical streaks with the TT553-only credit rule as the starting model.

[Protocol](protocol.json) · [Scores](summary.json) · [Verification](signed.json) · [Learner](../../scripts/experimental/tt635_earned_preparation.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt635_earned_preparation "$i" & done
wait
python -m scripts.experimental.tt635_report
```
