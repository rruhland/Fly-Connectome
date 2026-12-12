# Retrieve the preparation from the first visual cue

**Stop this skill.** Beginning at the cue gave the learner time to recover 91 of 116 shots from changed starting postures. Simply tracking the stored references matched it. On the 101 arrivals from different games the learned preparation lost 20 and recovered five relative to the original preparation.

| Preparation | A vision and changed body / 116 | Two changed angles / 232 | Separate B / 101 |
|---|---:|---:|---:|
| Copy rates | 73 | 146 | 54 |
| Track references | 91 | 174 | 55 |
| Ramp to intermediate and final references | 88 | 175 | 52 |
| Learned inverse | 91 | 173 | 58 |
| Original B preparation | — | — | 73 |

Store the 103 paid approaches after TT686 A practice. At the first public cue retrieve the nearest by six optical values and use its attained public body state five ticks later as the goal. Repeat at +5 using the current sight for the +10 target. The inverse uses real and TT689 model practice from TT692. References, ramps and rates all come from exactly the same retrieved examples. Every policy uses the TT686 finish learned on A at +10 with its current measured body.

All A observations, including 13 unresolved shots, use the other starting body from TT687. These 116 pairings contain just 48 distinct B bodies. We also tested both lateral changes from TT686 on each history, applying the projection to each incoming packet. Those body and angle combinations are synthetic. All B observations are unaltered, one trial per method per observation in the isolated nominal rehearsal. Only 57 of 101 B sights retrieved the same episode at both times. No fresh starts. Grading used 90.6 CPU seconds.

[Registration](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt693_recall_route.py)

```bash
m=scripts.experimental.tt693_recall_route
python -m "$m" design
for i in 0 1 2 3; do python -m "$m" "$i" & done
wait
python -m "$m" report
```

The design command regenerates the untracked inverse training cache `paths.npz` before running workers.
