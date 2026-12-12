# Which part of the successful movement is missing?

**The first five controls after cue +10 explain most of the gap.** Replacing just those controls of the predicted drive with the actual demonstration increased nominal returns from 233 to 241. Replacing the last five gave 226. Supplying only a quarter of the correction across the movement gave 242.

| Source of the drive after cue +10 | Legal / 250 | Gains | Losses |
|---|---:|---:|---:|
| Direct TT655 | 233 | 0 | 0 |
| 25% actual correction | 242 | 11 | 2 |
| 50% actual correction | 244 | 14 | 3 |
| Demonstration | 247 | 15 | 1 |
| Actual first five only | 241 | 13 | 5 |
| Actual last five only | 226 | 1 | 8 |
| Actual first control only | 233 | 6 | 6 |
| Half correction from closest earlier flight | 225 | 4 | 12 |
| Shuffled half correction | 222 | 3 | 14 |
| Smoothed half correction | 233 | 4 | 4 |

The upper rows deliberately reveal the teacher's future drive as a diagnostic. The direct controller and final three rows use only prior game memory with public observations. For each of the 960 earlier donors compute the difference between its actual drive and a prediction omitting the entire donor game. These differences did not transfer.

The grader uses the same fixed joint feedback for every comparison. All 250 starting postures are teacher-prepared and all actual demonstrations earned a legal return. One game accounts for 190 of those shots. Counts describe the model and cannot establish a native record. Grading took 56.0 CPU seconds.

[Protocol](protocol.json) · [Outcomes by game](summary.json) · [Experiment](../../scripts/experimental/tt662_correction_ceiling.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt662_correction_ceiling "$i" & done
wait
python -m scripts.experimental.tt662_report
```
