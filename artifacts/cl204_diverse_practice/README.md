# CL204 · Varied table practice transfers to two withheld movements

[Protocol](PROTOCOL.md) · [Schedules and scoring](../../scripts/continual/diverse_practice.py) · [Learning rule](../../scripts/continual/motion_steps.py) · [Results](results.json)

**After 32 varied practice strokes the arm forecast its blade within 10 mm at the median on both groups.** Practice one stroke on each earlier arrival, cycling through nine ways to prepare and strike. Never train on the two wide sweep variants or the mixed player. The learner only sees encoder transitions and issued references. Test eight controls ahead, about 133 ms, starting at tick six on the two withheld movements. No further measurements until scoring.

| Practice strokes | A stock | A varied | B stock | B varied |
|---|---:|---:|---:|---:|
| 1 | 74.9 | 74.9 | 81.0 | 68.0 |
| 8 | 150.1 | 27.3 | 125.0 | 21.6 |
| 32 | 65.3 | 8.5 | 28.8 | 9.7 |
| 103 | 105.1 | **7.0** | 52.9 | **7.5** |

Cells are median center error in mm across 46 and 58 native records on 23 and 29 different earned arrivals. For varied practice take the median of the nine schedules, one for each starting offset. Schedules reuse the same arrivals and the two motions often have similar commands. The simple rate cap gave 54.1 and 25.9 mm. Stock training can actually increase long-horizon error on these movements. Varied practice used 2,648 to 2,745 encoder changes vs 2,899 for stock. After 103 varied examples, medians across schedules ranged from 4.9 to 15.3 mm on A and 5.7 to 9.1 mm on B. The median of the schedules' 90th percentiles was 20.4 and 20.5 mm. Median face errors were .0083 and .0095 radians.

## Success and failure

Take ten encoder changes from each stroke. The learner sees no reward. Award is used only to form the groups.

| Examples | A mm | B mm |
|---|---:|---:|
| 16 wins | 25.6 | 19.2 |
| 16 faults | 23.2 | 16.5 |
| 8 of each | 26.5 | 13.8 |
| 16 of each | 14.8 | 11.4 |

Doubling the data helped both pure groups. Mixing at the same cost helped on B only. There is no replicated evidence yet that mixing by outcome is intrinsically better. The physical prediction passed the transfer test. Require an actual movement intervention before drawing a conclusion about scoring. This result uses old branches and a shared optical arm calibration. No complete games or hardware tests.

Recount with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.diverse_practice`. CPU 1.31 seconds after loading CL202 recordings.
