# CL618 · Use ongoing motion to infer a change in command strength

[Protocol](PROTOCOL.md) · [Motor](../../scripts/continual/drive_motion.py) · [Verifier](../../scripts/continual/drive_motion_score.py) · [Evidence](results.json) · [Tests](../../tests/test_drive_filter.py)

Keep the [CL617](../cl617_drive_filter/README.md) native intervention, mixed prior and inverse controller. Replace the tracking assumption with a model of one-cycle displacement. On 3,805 disjoint table transitions, measure departures from a bounded .045 rad per tick follower. For each hypothetical input gain and each joint, use the 16 nearest prior cases of velocity, gap and command change to estimate mean and uncertainty. Reweight gain hypotheses with the likelihood of the newly observed rounded encoder displacement. Simple retains the same filtering and compensation with only the bounded follower and fixed uncertainty. No supplied gain outside the informed comparison. The nominal movement is assisted and each attempt starts from an archived state.

| Legal shots | Original | Uncompensated | Carry | Reset | Simple | Informed |
|---|---:|---:|---:|---:|---:|---:|
| Ordinary / 38 | 27 | 27 | 27 | 27 | 27 | 27 |
| Weaker / 29 | 20 | 16 | 20 | 21 | 21 | 19 |
| Stronger / 26 | 22 | 18 | 22 | 21 | 22 | 22 |
| Total / 93 | 69 | 61 | 69 | 69 | 70 | 68 |
| First shot in changed block / 12 | 9 | 9 | 8 | 9 | 9 | 9 |
| Remaining changed shots / 43 | 33 | 25 | 34 | 33 | 34 | 32 |
| Final ordinary block / 17 | 10 | 10 | 10 | 10 | 10 | 10 |

**Within-movement adaptation passed. Carry and learned dynamics superiority failed.** The controller saved 11 altered shots and displaced three, gaining six even after removing the best launch. It preserved every normal win. Informed compensates the current command only, subject to clipping. The filter also tries to correct accumulated error, so informed is not an upper bound.

At command eight the mean absolute gain error on altered inputs fell from .244 with CL617 to .024. On the first shot after a change, error at command two was .353 vs .220 reset. For later shots in the same block it was .020 vs .220 reset. Both carry and reset receive the same motion model at the start of each stream. Reset still learns every cycle. Thus the saved shots are evidence for adaptive feedback against an uncompensated control. These comparisons cannot establish that learned dynamics are necessary or that keeping estimates across attempts improves play. [CL619](../cl619_drive_retest/README.md) challenges adaptation under faster changes.

Verified 93 matched native opportunities with identical restored original, uncompensated and informed contact and award. The callback includes rounded encoder processing, posterior update and the new joint write. Among 3,756 carry calls, median was 1.176 ms, p99 10.51 and peak 121.82. Eighteen exceeded 16.67 ms under load. Simple had .069 ms median and five overruns. Neither includes base control, vision or transport.

Use CL510 settings. Run `python -m scripts.continual.native_batch drive_motion 0 1 2 3` then `python -m scripts.continual.drive_motion_score`. Primary implemented and verified the study. Recorded CPU time 167.31 s.
