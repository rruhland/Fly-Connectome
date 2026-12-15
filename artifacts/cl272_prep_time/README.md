# CL272 · More preparation time opens the low return

[Protocol](PROTOCOL.md) · [Native intervention](../../scripts/continual/prep_time.py) · [Score](../../scripts/continual/prep_time_score.py) · [Results](results.json)

On the eleven low misses in CL271, give the arm a head start toward the practice teacher's windup posture, then restore the original ball and play the same movement from the new arm state. All 57 original approaches matched. The teacher knows the future flight. Time is added in isolation with the ball out of play. The experiment asks whether these poses can work on the actual body under load. It does not give a feasible trigger or qualify any rally.

| Extra time | Valid options / 57 | Median joint error at cue, rad | Median closest offset, mm | Inputs touched / 11 | Legal / 11 | Stable / 11 |
|---|---:|---:|---:|---:|---:|---:|
| None | 57 | 1.871 | 230 | 0 | 0 | 0 |
| .2 s | 57 | 1.487 | 78 | 11 | 5 | 5 |
| .6 s | 54 | .400 | 39 | 11 | 11 | 11 |
| 1.5 s | 43 | .001 | 43 | 11 | 11 | 11 |

A shot is covered when any one of its available options succeeds. Stability requires the same movement on both ±1 mm checks. Joint error is the largest absolute deviation from the windup for one option. Offset is ball to blade center for trials with a recorded approach. At .6 s one valid start had no recorded approach. The median vertical offset dropped from 204 to 45 mm already at .2 s. All five stable rescues at .2 s are on distinct launches.

Three preparations at .6 s and four at 1.5 s violated blade clearance with the table. Ten more at 1.5 s failed the combined-state check. No speed failures. The twelve-tick intervention passed. Test the real lead time of the first optical cue and the risk of displacing other successful movements. Keep the teacher in diagnosis only.

Run `python -m scripts.continual.prep_time 0`, repeat with 1, then `python -m scripts.continual.prep_time_score` under CL161 settings.
