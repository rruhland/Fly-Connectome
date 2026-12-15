# CL062 · Withholding an attachment exposed negative transfer

[Protocol](PROTOCOL.md) · [Implementation](../../scripts/continual/unseen_tool.py) · [Scores, actions and probe counts](results.json) · [Tests](../../tests/test_unseen_tool.py)

**Stop this shared value fit.** The online player did worse than freezing the practice fit on the later TT2052 shots with new equipment. On rapid it tied frozen and displaced familiar wins on the separate probe. The first five rapid inputs offered no legal award for any of the three actions in any attachment setting. Improving the selector alone cannot solve those five.

The player fits one quadratic function of red blade solid angle in the wrist camera and the signed change to wrist roll. The interaction lets it learn a directional association. The upper confidence bonus used for the first six movements follows the ridge approach in [MABWiser](https://github.com/fidelity/mabwiser/blob/master/mabwiser/linear.py). One score updates a 6 × 6 matrix and a six-entry vector. There is no access to alternate awards during play. The three bounded movements come from the same direct player with small different wrist rotations. External ball observations are unchanged.

Practice tries one action per historical arrival and attachment, 87 × 2. Withhold the third setting. Each test starts on that new tool, switches to a familiar tool, then repeats both using different launches. Sum all six ordered pairs. The 55 primary and 61 rapid shots have separate launch IDs from each other and practice. The six orders are dependent, with 156 primary and 180 rapid new-tool decisions per viewing condition. These are historical isolated actions. No new games were run.

| New attachment only | Primary legal / stable | Rapid legal / stable |
|---|---:|---:|
| Carry | 68 / 50 | 48 / 42 |
| Frozen | 68 / 54 | 50 / 42 |
| Cold | 62 / 55 | 44 / 36 |
| Reset each launch | 68 / 54 | 48 / 40 |
| Wins only | 67 / 52 | 50 / 40 |
| Faults only | 66 / 50 | 47 / 39 |
| No exploration bonus | 68 / 50 | 48 / 42 |
| No interaction | 68 / 48 | 44 / 36 |
| Image similarity from CL061 | 65 / 50 | 48 / 40 |
| Tool ID with greedy counts | 66 / 52 | 44 / 34 |
| Cycle after failure | 59 / 49 | 36 / 29 |
| Uncorrected | 68 / 48 | 44 / 36 |

Stable requires an award and survival of both 1 mm shifts. Carry earned 18/30 stable in the first five new exposures on primary vs 16/30 cold. For new-tool visits one and two it earned 22 and 28 stable, respectively, on different inputs. Holding out the center produced 22 of the 50 stable primary returns across two orders, with the two extremes contributing 28 across four orders. On rapid the corresponding split was 14 and 28. Across both familiar and new settings the primary comparison gained three stable wins and displaced six vs frozen. Rapid gained two and displaced one. A tilted wrist view gave 50 and 42 stable on new equipment vs 54 and 40 frozen. Neither view passed the criteria.

**Retention.** Before and after each stream, freeze the learner and test the familiar attachment on the other panel. After the primary inputs, ordinary camera probes improved from 57 to 61 stable with four added and zero lost. After rapid inputs they fell from 144 to 138 with eight added and 14 lost. Under tilted aim, 57 rose to 61 and 141 fell to 136. The probe is disjoint from each live stream and does not alter its memory. The repeated grades are not independent replication.

Use the existing [CL059 actions](../cl059_blade_rotation/README.md) and [CL061 camera observations](../cl061_visual_recall/README.md). CPU time 1.23 seconds including input validation.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.unseen_tool
.venv/bin/python -m pytest -q tests/test_unseen_tool.py
```
