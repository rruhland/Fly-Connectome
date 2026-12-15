# CL277 · Early movement had a high cost on ordinary wins

[Plan](PROTOCOL.md) · [Learner](../../scripts/continual/reply_memory.py) · [Locked choices](choices.json) · [Interventions](../../scripts/continual/reply_trials.py) · [Results](results.json)

Before seeing paired scores, read one earlier experience closest to the camera and joint reference at credit. Write after the launch, using a failure followed by evidence of a suitable low trajectory as a reason to prepare next time. Other measurements count against. No branch feedback entered the learner. This measures recommendations under unchanged historical stock play, with native interventions on single shots. The 85 CL242 and 29 CL255 replies included 74 eligible shots. The other 40 followed a serve return. The 33 eligible practice episodes from CL152 supplied zero positive labels.

| Method | Early moves | Net legal A / 40 | B / 17 | CL255 / 17 | Saved | Lost |
|---|---:|---:|---:|---:|---:|---:|
| Frozen, reset, wins only or wait | 0 | 0 | 0 | 0 | 0 | 0 |
| Online | 5 | +1 | −1 | −1 | 1 | 2 |
| No starting experience | 9 | +1 | −1 | −3 | 1 | 4 |
| Mistake writes only | 7 | +1 | −1 | −1 | 1 | 2 |
| Exclude joint reference | 5 | +1 | −1 | −1 | 1 | 2 |
| Always prepare | 74 | −17 | −6 | −9 | 6 | 38 |
| CL275 broad | 9 | +2 | +1 | −2 | 4 | 3 |
| CL276 hand-selected | 6 | +3 | +1 | 0 | 4 | 0 |

The learned decision saved 13050 leg 5, which the hand-selected rule missed. It cost two wins elsewhere. Reversing the last write reduced the pooled difference from −1 to −2. No replicated gain. The best possible choice on this finite comparison is +6 and the existing retrospective rule already gets +4. Stop learning selection for this one movement. All starts use aligned command checks, including the original score. No invalid preparations. The alternative changes the arm during the actual interval with the original opponent and camera stream held fixed.

## Where the stroke applies

On the five [live uses](../cl276_live_low/README.md) the public onset forecast projected the ball to lateral coordinates .190, .235, .181, −.174 and .182 m at y = −1.28 m. The negative one missed. It had been moving right but remained across the table from the intended strike. Also, projecting backward from the deeper plane through a bounce produced impossible vertical coordinates .609 and .661 m on two actual wins. These are errors in the proxy for learning a suitable response. The deployed stroke used only the projected time. Keep this limitation attached to the comparison.

Under CL161 settings run the modules reply_capture, reply_choices, reply_trials (arguments 0, 1, 2 separately), then reply_score in scripts.continual. Capture, decisions and trial workers took 156.82 CPU seconds.
