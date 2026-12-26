# CL1295 · Learn velocity feedback for short flights

[Protocol](PROTOCOL.md) · [Training](../../scripts/continual/sliding_fit.py) · [Actor](../../scripts/continual/sliding_skill.cjs) · [Run](../../scripts/continual/sliding_skill.py) · [Audit](../../scripts/continual/sliding_skill_score.py) · [Weights](weights.json) · [Results](results.json)

**One to nine powered returns across 32 drops, each a single.** All nine were on the .56 ball. No wins on .46 or on first attempts. No pairs or sustained warnings. The median remains zero. The same release (129304) missed activation. One more early expiry (129307) in addition to 129310, 129316 and 129331. Four held controls remained still.

| Matched measure | CL1293 online | Learned short-flight policy |
|---|---:|---:|
| Powered second by room | 1 / 0 / 0 / 0 | 2 / 1 / 2 / 4 |
| Rapid arm reversals/s | 2.81 | .88 |
| All arm reversals/s | 10.57 | 7.16 |
| Median normalized jerk | 811 | 568 |
| Ended at the edge | 15 | 14 |

The common measured movement window totals 18.17 s. Removing the strongest room leaves five returns vs one. No earlier success was displaced. The improvement includes changes to later calibration from earlier actions.

Learn a six by three matrix by sampling weights, simulating, rewarding a subsequent lift and updating the weight distribution from better results. No backpropagation. Training uses archived starts with nonzero short-flight weight and the [CL1294](../cl1294_sliding_impact/README.md) simulator. Pan and roll follow archived commands in training. The training proxy holds pitch after the opening and approximates the other controller during partial blending. Full evaluation issues all five joint decisions again from camera and body feedback. Each half uses only weights fitted on the other two rooms. Both halves share physical assumptions and earlier research choices.

The actor maps predicted time remaining, learned optical rebound and recent joint commands to three new increments each tick. It mixes this output continuously with the earlier controller across ratios .58 to .64. The model sees no actual restitution or contact. The initial broad prior gives the unchanged player on the first exposure. Reuse has to wait for camera evidence of a short flight. The urgency comes from that forecast, which can be wrong on an exchange. See [CL1296](../cl1296_sliding_switch/README.md) for a single common model with a short initial estimate and a fixed-estimate comparison.

Run `python -m scripts.continual.sliding_fit`, `python -m scripts.continual.native_batch sliding_skill 0 1 2 3` and `python -m scripts.continual.sliding_skill_score`. Fitting 9.00 CPU s, generation 155.46 and verification 54.94. Numeric summaries include CPU timing, which varies across runs.
