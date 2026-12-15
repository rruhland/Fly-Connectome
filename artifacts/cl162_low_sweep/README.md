# CL162 · A low sweep reached every wide target but earned no return

[Protocol](PROTOCOL.md) · [Motion](../../scripts/continual/low_sweep.py) · [Trials](../../scripts/continual/drive_trials.py) · [Scorer](../../scripts/continual/drive_trials_score.py) · [Results](results.json)

An independent review suggested keeping shoulder and elbow near their low stops, with a pan and wrist flex drive. Recompute the roll to keep lateral aim as the pan and flex angles change. On 12 development and four separate shots passing beneath the original blade, all seven and two wide shots made contact. None of the seven narrower arrivals did. Of the nine touches only five went forward. The coupled stroke made **zero legal returns**. Median absolute pan error near encounter was .040 and .013 rad, roll .026 and .021 rad, on the respective wide subsets.

Holding roll fixed gave one nominal development win. The slower comparison with shoulder and elbow movement gave two, including one stable on both 1 mm shifts. No comparison saved a separate low miss. Adding the predicted low correction to CL151 left legal and stable counts unchanged across the full 155. Stop this sweep. Physical reach was a constraint on narrower arrivals. On the wide ones a touch often failed even to send the ball toward the other court. Reissues cost 99.15 worker CPU seconds. The original camera tracks were held fixed for the incoming movement only. No live games or hardware.

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.low_sweep
.venv/bin/python -m scripts.continual.drive_trials_score low
.venv/bin/python -m pytest -q tests/test_drive_trials.py
```
