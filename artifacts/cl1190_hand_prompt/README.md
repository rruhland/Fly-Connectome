# CL1190 · A framing prompt rescued 11 of 13 missed starts in simulation

[Protocol](PROTOCOL.md) · [Environment](../../scripts/continual/hand_prompt.py) · [Player](../../scripts/continual/hand_prompt.cjs) · [Replay](../../scripts/continual/hand_prompt_score.py) · [Results](results.json) · [Tests](../../tests/test_hand_prompt.py)

On four repeated installations, interleave hand heights 218–337 mm, two backgrounds, changing grip, camera delays and rebound. Each has eight drops and a held descent. The first impact is passive. Count a powered contact at upward speed above .05 m/s and rise at least 45 mm. A start means the player activated. A powered second is the second contact on a drop meeting the powered criterion. Include missed starts as zero.

**The person changes the task.** During an extra second of holding, inspect ten raw images per camera using [CL1189](../cl1189_held_frame/README.md). When the wrist sees the ball and the side sees the paddle alone, or the side lacks top margin, simulate a person lowering the ball and fingers by 55 ± 9 mm. This also changes the flight time and energy. The setup check gets no height. The player gets no hint, uses fresh images for leveling and identity, and continues learning the grip. The simulator changes the hand between bursts. It does not render the person's intervening motion or measure human reaction time.

| Condition | Changes / 32 | Starts | First drops with powered second / 4 | Powered seconds / pairs / triples | Hits | Median / best run |
|---|---:|---:|---:|---:|---:|---:|
| Usual two seconds | 0 | 19 | 2 | 9 / 1 / 0 | 11 | 0 / 2 |
| Wait another second | 0 | 19 | 2 | 9 / 1 / 0 | 11 | 0 / 2 |
| Respond to prompt | 13 | 30 | 3 | 17 / 2 / 2 | 23 | 1 / 4 |
| Same prompt, freeze joint learning after setup | 13 | 30 | 3 | 17 / 2 / 0 | 19 | 1 / 2 |
| Always adjust | 32 | 30 | 3 | 20 / 3 / 1 | 25 | 1 / 4 |

The prompt flagged all 13 missed releases of the equal wait and none of its 19 starts. After adjustment, 118413 and 118415 still failed. Both had a paired reference, then one observation with release evidence and clearance but no identity verification at 143 and 122 ms respectively. Keep the veto. One of four held controls also prompted. All stayed inactive for every method. The JSON coverage section includes these four holds. No sustained preparation flags. No hits on the eight .54 rebounds. One prompted trajectory remained open at the two-second horizon.

Compared to equal waiting, prompted hits gained 2, 2, 5 and 3 by installation with no lost powered seconds or pairs. Ongoing motor updates gained 0, 0, 3 and 1 vs freezing with no displaced prior wins, retaining matched rapid turns at 1.96/s and reducing jerk per speed from 700 to 669. The gains were longer runs on the strongest rebound. The prompt lost powered seconds on 118414, 118421 and 118422 and a pair on 118431 vs always adjusting, though matched rapid turns were lower at 1.92 vs 2.56/s. This assisted intervention passes the retry and startup comparisons only among the active alternatives. No universal height, readiness or table retention claim.

Run `python -m scripts.continual.native_batch hand_prompt 0 1 2 3` then `python -m scripts.continual.hand_prompt_score`. Python CPU 932.48 s generation and 389.68 s verification, excluding Node. Discarded two earlier generations (845.74 and 923.98 s plus incomplete scoring). The first bound an older optical estimator due to module order. The second let preview frames initialize player rotation. Added regression tests and regenerated every condition. Downstream comparisons use the verified version.
