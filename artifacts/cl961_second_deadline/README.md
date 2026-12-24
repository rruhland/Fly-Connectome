# CL961 · Preparing for a second arrival rescued three fourth contacts and lost the longest run

[Protocol](PROTOCOL.md) · [Readout](../../scripts/continual/second_deadline.cjs) · [Replay](../../scripts/continual/second_deadline_score.py) · [Results](results.json)

**Stop this change.** Three new successes through fourth on 95701, 95704 and 95718 with none displaced. The best run fell from eight to four. Total strikes fell by one and edge losses increased by one. The gain at the fourth contact alone would be misleading.

| Observation used for later arrival | Active at second / through third / through fourth | Active / near target | Edge / settled | Reversals/s | Jerk/speed | Median stop excursion ° |
|---|---:|---:|---:|---:|---:|---:|
| CL960 single arrival | 14 / 11 / 4 | 35 / 0 | 8 / 8 | 16.86 | 723 | .087 |
| Estimate flight, repeat lift | 14 / 11 / 7 | 34 / 0 | 9 / 7 | 16.55 | 764 | .070 |
| Fixed flight, repeat lift | 14 / 10 / 6 | 33 / 1 | 8 / 8 | 15.98 | 747 | .084 |
| Estimate flight, zero later lift | 14 / 10 / 6 | 31 / 0 | 8 / 8 | 15.28 | 717 | .107 |

Each role faced the same 16 simulated .74 releases and four holds as [CL960](../cl960_rebound_cross/README.md), with identical release decisions and no early writes or activation on held descents. Median longest run two throughout. Median paddle speed at contact four was 96 mm/s for repeated lift vs −3 for the single arrival, conditioned on reaching that contact. Median speed at contact two fell from 186 to 156 mm/s. The relative motion screen passed. Its early movement window and stop check cannot establish hardware safety.

After the first optical confirmation, add another pitch and four lift constraints one estimated period after the current request. Compute only the current joint increment from the learned response and pending motion. Keep body and steering learning from CL960. Replay the public controller, motor and optics, independently solve the two-arrival equations on 1,153 readouts, and compare matching histories until the first different command. With CL957 dependencies run `python -m scripts.continual.native_batch second_deadline 0 1 2 3` then `python -m scripts.continual.second_deadline_score`. 268.42 Python CPU seconds including audit, excluding child Node.
