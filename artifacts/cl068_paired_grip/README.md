# CL068 · Good matching did not guarantee a good action

[Protocol](PROTOCOL.md) · [Paired wrist capture](../../scripts/continual/paired_grip.py) · [Scoring](../../scripts/continual/paired_grip_score.py) · [Results](results.json)

**Keep the representation for diagnosis. Stop the local reward rule.** The nearest visual match had the same twist on all 18 new wrist views. The actual action chosen from the 30 nearest rewards matched 14 times, below the required 15. The seven wrong decisions across both panels all selected zero correction where a turn was indicated. No drop was attempted.

| Method | CL067, 15 | Six fresh aims, 18 |
|---|---:|---:|
| Paired visual memory, chosen outcome only | 12 | 14 |
| Original images only | 5 | 8 |
| Solid angle alone, paired | 5 | 8 |
| Ignore view | 5 | 6 |
| Nearest segment, read its true twist | 15 | 18 |
| Median template with true tool labels | 15 | 18 |

Each of the 261 table images was reproduced exactly at the mask level, then paired with another rendering at identical posture but a 12 mm longer grip. For the ordinary, positive and negative twists, median changes in log angular area were −0.158, −0.155 and −0.164. Grip length alone can cause a large shift. The readout has access to these pairings by construction. It only observes the reward of one action per onset reported for the original grip. The three-dimensional mechanical twist is never supplied. The two labeled checks use privileged labels for scoring only.

Each pair defines a line segment in a space of angular moments. The learner uses points near that segment to retrieve experiences under different attachments. There are still only three actual twists, seen during practice. None of the views tests a real camera or a new racket. Capture took 59.47 CPU seconds and scoring 1.08.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
# Optional optical recapture
# for i in 0 1 2 3; do .venv/bin/python -m scripts.continual.paired_grip "$i" & done
# wait
.venv/bin/python -m scripts.continual.paired_grip_score
.venv/bin/python -m pytest -q tests/test_paired_grip.py
```
