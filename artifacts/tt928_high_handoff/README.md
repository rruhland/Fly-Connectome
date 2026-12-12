# Four ticks matter for high shots

[Plan](protocol.json) · [Results](summary.json) · [Source](../../scripts/experimental/tt928_high_handoff.py)

Use the three high failures recovered by TT914 and four by TT922. Confirm the exact teacher tape and reward. Let the learner begin the movement, then give it the teacher's own future commands for this same shot, or convert those commands to feedback drives with the teacher body history and use live encoder feedback. Every altered movement is reissued through the physical award.

| Handoff after onset | Teacher commands | Teacher movement with feedback |
|---|---:|---:|
| 6 controls | 1/7 | **6/7** |
| 10 controls | 0/7 | 1/7 |

The sole late rescue differs from all six early rescues. This is a same-shot diagnostic with privileged access to a successful demonstration during training. The results support learning earlier feedback movements. They give no estimate of performance on a new shot. Reproduce with `python -m scripts.experimental.tt928_high_handoff run`. 69 CPU seconds.
