# Does practicing neighboring shots spread a newly acquired movement?

[TT2370](protocol.json) started from 13 verified TT2366 movements. Each is a ten-coordinate adjustment to the current optical prediction, applied by the existing joint motor. The lessons were 20 historical rapid exchanges and 43 deep drill approaches from 62 launches. At each step choose the unseen approach nearest any earlier lesson or anchor in public optical and joint coordinates. This order requires the archived lessons in advance.

First try the nearest stored success unless the same adjustment failed at an equally close or closer input. Fall back to TT2051 when no adjustment qualifies. The second try uses TT2051 or a random perturbation if already chosen. Rank those starts by legal outcome then TT2322 feedback from measured motion with requested motion as fallback. Try two symmetric pairs around the better start. Noise is seeded by approach. Save the first success and all failures for later approaches. A paired success means that the earliest earned movement also returned both isolated ±1 mm height shifts. These are native snapshot practice trials. Only the first try measures immediate transfer.

[TT2371](../tt2371_curriculum_exam/protocol.json) froze each resulting policy and issued one movement per evaluation approach. From 59 later TT2270 low approaches, excluding all launches represented in the original 14 or practice 63 left 28 approaches from 22 launches. The earlier 99 measure interference with the existing controller. All are historical development data.

| Policy | First /63 | By six | Paired | Later /28 | Later paired | Earlier /99 | Anchors /13 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordered with memory | 7 | 17 | 5 | 10 | 6 | 30 | 13 |
| Shuffled with memory | 8 | 18 | 5 | 10 | 6 | 29 | 13 |
| Initial archive frozen | 2 | 13 | 4 | 3 | 0 | 13 | 13 |
| No initial archive | 8 | 14 | 3 | 7 | 4 | 40 | 2 |
| Store only successes | 7 | 16 | 4 | 10 | 6 | 28 | 13 |
| Independent TT2051 | 10 | 17 | 4 | 12 | 9 | 46 | 2 |

[TT2372](../tt2372_curriculum_audit/summary.json) rebuilt decisions and graded inputs from saved observations. No first choice used a donor from the same launch. Median donor distance was 1.564 ordered and 1.575 shuffled. Ordered first attempts earned 4/20 rapid and 3/43 drill. Independent practice earned 5/20 and 5/43.

Ordered practice improved over the frozen archive but missed every promotion criterion. Exact recall of all 30 stored movements and legal reissues of all 13 anchors masked the displacement of 21 earlier TT2051 successes with only five gains. On the later set it lost three and gained one. Assess both archived recall and interference with the broader prior skill. Retire this order and unrestricted movement copying. No new games or changes to the deployed policy.

## Reproduction

Use the project virtual environment, PYTHONPATH=.:src, MUJOCO_GL=egl and one thread for OpenBLAS, OpenMP and LP. In a clean output tree run each module with python -m scripts.experimental followed by a dot and the module name.

1. tt2370_neighbor_curriculum design, then run SLOT in three processes for slots 0, 1 and 2.
2. tt2371_curriculum_exam 0
3. tt2372_curriculum_audit

[Regression tests](../../tests/test_tt2370_neighbor_curriculum.py) replay the saved decision records.
