# Online credit for recalled movements over complete streaks

**Stop this installation.** The carried learner earned 97 returns compared with 55 for reset and 57 for fixed recall. Untouched TT553 earned 100. All four medians were two. Giving credit to earlier movements helped here but did not establish an improvement over the retained learner.

| Controller | Total | Median on 16 paid starts | Best | Opponent answered | Unequal reads |
|---|---:|---:|---:|---:|---:|
| TT553 | 100 | 4.5 | 22 | 100 | — |
| Fixed mean | 57 | 3 | 11 | 57 | 0/57 |
| Reset each start | 55 | 3 | 10 | 55 | 5/55 |
| Carried | 97 | 4 | 26 | 93 | 68/97 |

All 24 TT595 closing starts ran to an actual arm failure in each role. These are historical. TT553 controls the opening. The same eight starts ended immediately in all arms. At onset plus ten on each subsequent incoming stroke, retrieve three earlier strokes and follow a weighted average of the next five joint references. On the public outcome, add reward minus the previous smoothed rate to each used stroke's bounded log weight. A shared update can change future relative weights when a stroke reappears with other neighbors. The controller has no teacher, planning or hidden-state access.

The audit reconstructed the weights and reference outputs at each read. All 97 carried reads received updates, 81 successes and 16 faults. The 24 first offers had no late read by design. The player improved seven games and shortened seven compared with TT553. The carried run cost 163.1 CPU s and its best 26 independently replayed from 2,597 commands with clearance. Four opponent misses continued to new serves. The reply rate of 95.9% falls short of the goal. The historical [TT621](../tt621_later_recall/README.md) following-shot gains did not transfer to sustained play.

[Registration](protocol.json) · [Results](summary.json) · [Signed witness](witness-14.json.gz) · [Learner](../../scripts/experimental/tt622_continual_recall.py) · [Audit](../../scripts/experimental/tt622_report.py)

```bash
for role in carry reset frozen; do python -m scripts.experimental.tt622_continual_recall "$role" & done
wait
python -m scripts.experimental.tt622_report
python - <<'PY'
from scripts.experimental import tt622_continual_recall as C, tt613_witness as W
with C.context():
    W.verify(14)
PY
```
