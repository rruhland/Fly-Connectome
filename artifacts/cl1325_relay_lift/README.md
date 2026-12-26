# CL1325 · Coordinate two lifts at the first optical revision

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/relay_train.py) · [Fit](fit.json) · [Player](../../scripts/continual/relay_lift.cjs) · [Sessions](../../scripts/continual/relay_lift.py) · [Audit](../../scripts/continual/relay_lift_score.py) · [Results](results.json) · [Tests](../../tests/test_relay_lift.py)

**Rapid reversals fell 28% at similar speed. Powered returns tied CL1296.** Keep this as a motion candidate only. Training found 11 pairs in 16 strong starts that survived both velocity shocks, up from three. In separate sessions the ball often left before a third hit.

Use 16 CL1321 starts selected by a public estimate above .65 at the first detected change of approach. Fit 23 weights by ranking populations under three possible vertical speed changes. The readout uses the first revised arrival time, previous optical estimate and the last issued joint positions and increments. Update pitch one increment at a time for at most nine ticks beyond predicted contact, then restore normal feedback with a limit on abrupt changes. The time reference stays fixed within this stage. Roll, pan and expiry follow the existing player throughout. Training keeps earlier commands and side movements fixed. The closed-loop test rerenders observations and carries memory in each session separately.

| CL1296 development releases | Existing | New with older estimate deciding when to engage | New with current estimate |
|---|---:|---:|---:|
| Engaged new motor / 32 | 0 | 13 | 15 |
| Powered seconds | 21 | 21 | 21 |
| Consecutive pairs | 3 | 2 | 3 |
| Total powered hits | 24 | 23 | 24 |
| On first offers | 2 | 2 | 2 |
| After rebound changes | 4 | 4 | 5 |
| Other later drops | 18 | 17 | 17 |
| By room | 8, 6, 6, 4 | 7, 6, 6, 4 | 7, 6, 7, 4 |

Compared with the existing player the measured decision gained a pair on 129624 and lost one on 129604. Only four of 16 stronger offers reached third contact with the new decision. Median run one, best two. Same one missed activation and no sustained warnings. All held controls remained inactive. No evidence of an advantage from carrying memory between drops in this comparison. The older-estimate control changes only the decision to use the new motor.

Across 22.87 matched seconds, rapid reversals fell from 2.06 to 1.49/s and median jerk per speed from 580 to 517/s². Speed rose from 17.06 to 17.44 and overall reversals rose from 11.46 to 11.85/s. This does not establish smoother real shoulder settling. The simulator and public recordings differ in initial motion.

Run `python -m scripts.continual.relay_train`, then `python -m scripts.continual.native_batch relay_lift 0 1 2 3`, repeat with slots 4 5 6 7, then `python -m scripts.continual.relay_lift_score`. Training 22.83, generation 327.74 and verification 118.39 CPU s excluding external builds and verification subprocesses.
