# Does learning from randomized changes to preparation improve complete streaks?

**Stop this rule.** Carried learning improved on the same exploration without updates and on frozen TT635. It fell behind both resetting memory at the start of a streak and the original TT553. The apparent transfer on 16 balanced TT635 cases did not translate to the stronger full-game benchmark.

| Policy | Median | Total | Immediate faults | Best | Replies |
|---|---:|---:|---:|---:|---:|
| TT553 archive | 5 | 154 | 4 | 23 | 150/154 |
| Frozen TT635 | 2 | 102 | 4 | 19 | 102/102 |
| Exploration without learning | 2 | 99 | 4 | 13 | 99/99 |
| Reset memory per streak | 3.5 | 146 | 4 | 23 | 143/146 |
| Carry memory | 3 | 108 | 4 | 15 | 108/108 |

These are all 24 historical TT571 assignments per arm. The carry policy improved on TT553 seven times, tied four and shortened thirteen. It rescued two openings and lost two. All 24 first arrivals matched. The physical opponent returned every legal carried shot on this sample. Incoming lateral coordinates at the receive line spanned −0.338 to 0.340 m, heights 0.832 to 1.061 m and speed 2.91 to 5.06 m/s. This does not establish full coverage or a population reply rate. Only an actual arm fault closes a streak. An opponent miss preserves the count and a serve adds nothing.

The public state selects a ten-tick joint trajectory learned in TT635. One random sign per approach raises or lowers its share of the joint command by 0.16. The other share comes from simultaneous TT553 feedback. A salted hash of the public packet holds the sign fixed on identical approaches across policies. Each arm saw unique packets within its own run. After the award, multiply the sign by the reward minus a running success estimate and update the weight of similar preparatory movements. Only the public score updates memory. The frozen arm runs at 0.5 without exploration. The random control explores at that same mean without updates.

The carry audit recovered all 1320 intervention ticks. The learner changed the mean weight on 131/132 shots and saw 68 positive and 64 negative perturbations. It updated from 108 successes and 24 failures. The learned mean reached both bounds. This result gives no reason to tune the gain. Independent replay of the longest carried streak reproduced all 1,474 controls and clearance. Carry took 180 CPU seconds, replay 22.5. The first launch failed before recording play because the scoped forecast adapter omitted its feature module. The corrected adapter and hash were installed before all runs, leaving all assignments in place.

[Protocol](protocol.json) · [Scores and coverage](summary.json) · [Signed controls audit](witness-04.json.gz) · [Learner](../../scripts/experimental/tt636_exploration.py)

```bash
for r in carry reset random frozen; do python -m scripts.experimental.tt636_exploration "$r" & done
wait
python -m scripts.experimental.tt636_report
python - <<'PY'
from scripts.experimental import tt636_exploration as C, tt613_witness as W
with C.context():
    W.verify(4)
PY
```
